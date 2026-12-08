//! The works' files kept in an S3-compatible bucket (Cloudflare R2 in production), the server's disk a cache of it.
//!
//! Every file a work keeps (raws, PSDs, guiones, versions, rules, notes) is uploaded after it's written; what can be
//! made again (renders, caches, work folders, exports, the trash) never is. The queue is the difference between the
//! disk and `bucket.json` (what the bucket holds, as size and mtime): a pass every little while uploads what differs,
//! so a restart in the middle loses nothing, and a failed upload is tried again on the next pass. A file deleted on
//! disk is deleted from the bucket too.
//!
//! A chapter nobody opened for `CAPIKOMA_STORE_EVICT_DAYS` days (14) leaves the disk: its big files (PSDs, versions,
//! bases; [`EVICT_MIN`] and up), not its raws nor its small state (the lists, thumbnails and progress read them): only files whose upload is confirmed, and never while someone has it open, a job is on it
//! or an agent works on it. A request that names it (`p` and `ch` in its query) or a job on it brings it back first,
//! told to the app as `fetch` events («Trayendo el capítulo…»).
//!
//! Configured by environment: `CAPIKOMA_STORE_BUCKET`, `CAPIKOMA_STORE_ENDPOINT`, `CAPIKOMA_STORE_KEY_ID`,
//! `CAPIKOMA_STORE_SECRET`, `CAPIKOMA_STORE_REGION` (`auto`). None set: the disk alone, as before.

use crate::store::{now_ms, write_atomic};
use axum::response::IntoResponse;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};

/// Said when a chapter can't be brought back from the bucket now.
pub const NOT_BACK: &str = "No se pudo traer el capítulo. Prueba de nuevo en un momento.";

/// The smallest file eviction takes off the disk: below it a file costs the disk little and the screens read it.
pub const EVICT_MIN: u64 = 1_000_000;

type Fut<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

/// What the bucket does for us: S3 in production, a map in tests.
pub trait Remote: Send + Sync {
    fn put<'a>(&'a self, key: &'a str, body: Vec<u8>) -> Fut<'a, ()>;
    /// None: no such object.
    fn get<'a>(&'a self, key: &'a str) -> Fut<'a, Option<Vec<u8>>>;
    fn delete<'a>(&'a self, key: &'a str) -> Fut<'a, ()>;
}

/// The bucket's settings, from the environment.
#[derive(Clone)]
pub struct S3Cfg {
    pub endpoint: String,
    pub bucket: String,
    pub region: String,
    pub key_id: String,
    pub secret: String,
}

impl std::fmt::Debug for S3Cfg {
    // (the keys never printed)
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "S3Cfg {{ endpoint: {}, bucket: {}, region: {} }}", self.endpoint, self.bucket, self.region)
    }
}

impl S3Cfg {
    /// None: no bucket configured. A bucket without its endpoint or keys is an error said at startup.
    pub fn from_env() -> Result<Option<S3Cfg>> {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let Some(bucket) = var("CAPIKOMA_STORE_BUCKET") else { return Ok(None) };
        let (Some(endpoint), Some(key_id), Some(secret)) = (var("CAPIKOMA_STORE_ENDPOINT"), var("CAPIKOMA_STORE_KEY_ID"), var("CAPIKOMA_STORE_SECRET")) else {
            bail!("CAPIKOMA_STORE_BUCKET is set: CAPIKOMA_STORE_ENDPOINT, CAPIKOMA_STORE_KEY_ID and CAPIKOMA_STORE_SECRET too");
        };
        Ok(Some(S3Cfg { endpoint: endpoint.trim_end_matches('/').to_string(), bucket, region: var("CAPIKOMA_STORE_REGION").unwrap_or_else(|| "auto".into()), key_id, secret }))
    }
}

/// An S3-compatible bucket by path-style requests signed with AWS Signature V4 (R2, MinIO, SeaweedFS).
pub struct S3 {
    cfg: S3Cfg,
    http: reqwest::Client,
}

impl S3 {
    pub fn new(cfg: S3Cfg) -> S3 {
        S3 { cfg, http: reqwest::Client::builder().timeout(Duration::from_secs(600)).build().expect("http client") }
    }

    async fn send(&self, method: reqwest::Method, key: &str, query: &[(&str, String)], body: Vec<u8>) -> Result<reqwest::Response> {
        let path = format!("/{}/{}", uri_enc(&self.cfg.bucket, false), uri_enc(key, true));
        let mut q: Vec<(String, String)> = query.iter().map(|(k, v)| (uri_enc(k, false), uri_enc(v, false))).collect();
        q.sort();
        let qs = q.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("&");
        let url = format!("{}{}{}", self.cfg.endpoint, path, if qs.is_empty() { String::new() } else { format!("?{qs}") });
        let host = reqwest::Url::parse(&url)?.host_str().map(str::to_string).context("endpoint without a host")?;
        let host = match reqwest::Url::parse(&url)?.port() {
            Some(p) => format!("{host}:{p}"),
            None => host,
        };
        let secs = std::time::SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
        let (date, stamp) = amz_date(secs);
        let payload = hex(&Sha256::digest(&body));
        let canonical = format!("{method}\n{path}\n{qs}\nhost:{host}\nx-amz-content-sha256:{payload}\nx-amz-date:{stamp}\n\nhost;x-amz-content-sha256;x-amz-date\n{payload}");
        let scope = format!("{date}/{}/s3/aws4_request", self.cfg.region);
        let to_sign = format!("AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}", hex(&Sha256::digest(canonical.as_bytes())));
        let mut k = hmac(format!("AWS4{}", self.cfg.secret).as_bytes(), date.as_bytes());
        for part in [self.cfg.region.as_str(), "s3", "aws4_request"] {
            k = hmac(&k, part.as_bytes());
        }
        let sig = hex(&hmac(&k, to_sign.as_bytes()));
        let auth = format!("AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature={sig}", self.cfg.key_id);
        let r = self.http.request(method, &url).header("x-amz-date", stamp).header("x-amz-content-sha256", payload).header("authorization", auth).body(body).send().await?;
        Ok(r)
    }
}

impl Remote for S3 {
    fn put<'a>(&'a self, key: &'a str, body: Vec<u8>) -> Fut<'a, ()> {
        Box::pin(async move {
            let r = self.send(reqwest::Method::PUT, key, &[], body).await?;
            if !r.status().is_success() {
                bail!("uploading {key}: {}", r.status());
            }
            Ok(())
        })
    }
    fn get<'a>(&'a self, key: &'a str) -> Fut<'a, Option<Vec<u8>>> {
        Box::pin(async move {
            let r = self.send(reqwest::Method::GET, key, &[], vec![]).await?;
            if r.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(None);
            }
            if !r.status().is_success() {
                bail!("fetching {key}: {}", r.status());
            }
            Ok(Some(r.bytes().await?.to_vec()))
        })
    }
    fn delete<'a>(&'a self, key: &'a str) -> Fut<'a, ()> {
        Box::pin(async move {
            let r = self.send(reqwest::Method::DELETE, key, &[], vec![]).await?;
            if !r.status().is_success() && r.status() != reqwest::StatusCode::NOT_FOUND {
                bail!("deleting {key}: {}", r.status());
            }
            Ok(())
        })
    }
}

/// S3's URI encoding: everything but the unreserved characters (and `/` in a key's path).
fn uri_enc(s: &str, keep_slash: bool) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) || (keep_slash && b == b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hmac(key: &[u8], msg: &[u8]) -> Vec<u8> {
    let mut k = if key.len() > 64 { Sha256::digest(key).to_vec() } else { key.to_vec() };
    k.resize(64, 0);
    let inner: Vec<u8> = k.iter().map(|x| x ^ 0x36).chain(msg.iter().copied()).collect();
    let outer: Vec<u8> = k.iter().map(|x| x ^ 0x5c).chain(Sha256::digest(&inner)).collect();
    Sha256::digest(&outer).to_vec()
}

/// (`YYYYMMDD`, `YYYYMMDDTHHMMSSZ`) of a Unix time, UTC.
fn amz_date(secs: u64) -> (String, String) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // days to civil date (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let date = format!("{y:04}{m:02}{d:02}");
    let stamp = format!("{date}T{:02}{:02}{:02}Z", rem / 3600, rem / 60 % 60, rem % 60);
    (date, stamp)
}

/// What the bucket holds of one file, as it was on disk when it went up.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Entry {
    pub size: u64,
    /// The file's mtime (ms) when it was uploaded.
    pub mtime: u64,
    /// Taken off the disk by the cache policy (it's in the bucket only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub evicted: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Manifest {
    /// By path below the library (the bucket's key).
    files: BTreeMap<String, Entry>,
    /// When each chapter (`work/chapter`) was last asked for.
    opened: BTreeMap<String, u64>,
    /// The chapters with files off the disk (`work/chapter`): a request on any other asks nothing more.
    #[serde(default)]
    off: std::collections::BTreeSet<String>,
    /// The changes not yet written to `bucket.log`, and how many lines it has.
    #[serde(skip)]
    pending: Vec<u8>,
    #[serde(skip)]
    lines: usize,
    /// The chapters asked for since the log was last written (their time goes in then, not a line per request).
    #[serde(skip)]
    asked: std::collections::BTreeSet<String>,
}

/// One change to the list: a line of `bucket.log`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Op {
    Put { k: String, s: u64, m: u64, #[serde(default, skip_serializing_if = "std::ops::Not::not")] e: bool },
    Del { k: String },
    Open { k: String, t: u64 },
    Off { k: String, on: bool },
}

impl Manifest {
    fn apply(&mut self, op: Op) {
        match op {
            Op::Put { k, s, m, e } => {
                self.files.insert(k, Entry { size: s, mtime: m, evicted: e });
            }
            Op::Del { k } => {
                self.files.remove(&k);
            }
            Op::Open { k, t } => {
                self.opened.insert(k, t);
            }
            Op::Off { k, on } => {
                if on {
                    self.off.insert(k);
                } else {
                    self.off.remove(&k);
                }
            }
        }
    }

    /// A change made, and kept for the log.
    fn rec(&mut self, op: Op) {
        if let Ok(mut line) = serde_json::to_vec(&op) {
            line.push(b'\n');
            self.pending.extend(line);
            self.lines += 1;
        }
        self.apply(op);
    }

    fn put(&mut self, k: &str, e: &Entry) {
        self.rec(Op::Put { k: k.into(), s: e.size, m: e.mtime, e: e.evicted });
    }

    /// `bucket.json` (the list when it was last compacted), then `bucket.log` (each change since) over it. A last
    /// line cut by a crash is left out.
    fn load(state: &Path) -> Manifest {
        let mut m: Manifest = crate::store::read_state(&state.join("bucket.json"));
        if let Ok(log) = std::fs::read(state.join("bucket.log")) {
            for line in log.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
                match serde_json::from_slice::<Op>(line) {
                    Ok(op) => {
                        m.apply(op);
                        m.lines += 1;
                    }
                    Err(e) => tracing::warn!("bucket: a line of bucket.log left out: {e}"),
                }
            }
        }
        m
    }
}

/// Whether a file of the library (its path below it) goes to the bucket: a work's own files, not what can be made
/// again nor half-written ones.
pub fn kept(rel: &str) -> bool {
    let parts: Vec<&str> = rel.split('/').collect();
    if parts.len() < 2 || parts[0].starts_with('.') || parts.iter().any(|p| p.is_empty() || *p == "..") {
        return false;
    }
    let name = parts[parts.len() - 1];
    if name.contains(".tmp") || name.ends_with(".lock") || name.ends_with(".part") || name.contains(".bad-") {
        return false;
    }
    !(parts[1] == ".capikoma" && parts.len() > 3 && matches!(parts[2], "render" | "cache" | "work" | "tmp" | "trash" | "publish" | "psd-batch"))
}

/// The chapter of a work's file (its path below the work), of the work's `chapters`: the longest that holds it
/// (`raw/<ch>/…`, `pages/<ch>/…`, `.capikoma/<kind>/<ch>/…`, `.capikoma/<kind>/<sub>/<ch>/…`).
fn chapter_of<'a>(rel: &str, chapters: &'a [String]) -> Option<&'a str> {
    let parts: Vec<&str> = rel.split('/').collect();
    let starts: &[usize] = match parts.first() {
        Some(&"raw") | Some(&"pages") => &[1],
        Some(&".capikoma") => &[2, 3],
        _ => &[],
    };
    starts
        .iter()
        .filter(|&&s| s < parts.len())
        .map(|&s| parts[s..].join("/"))
        .flat_map(|rest| chapters.iter().filter(move |c| rest.starts_with(&format!("{c}/"))))
        .max_by_key(|c| c.len())
        .map(String::as_str)
}

/// Every chapter of a work: the folders below `raw/` that hold files (a chapter in a folder is `folder/chapter`).
fn chapters(work: &Path) -> Vec<String> {
    let mut out = vec![];
    let mut stack = vec![(work.join("raw"), String::new())];
    while let Some((d, rel)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let r = if rel.is_empty() { name } else { format!("{rel}/{name}") };
            if e.path().is_dir() {
                out.push(r.clone());
                stack.push((e.path(), r));
            }
        }
    }
    out
}

fn stat(p: &Path) -> Option<(u64, u64)> {
    let m = std::fs::metadata(p).ok().filter(|m| m.is_file())?;
    Some((m.len(), crate::library::ms(m.modified().ok())))
}

/// Every kept file of the library on disk: path below it, (size, mtime).
fn walk(root: &Path) -> BTreeMap<String, (u64, u64)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            let Some(rel) = p.strip_prefix(root).ok().map(|r| r.to_string_lossy().replace('\\', "/")) else { continue };
            if ft.is_dir() {
                // (the library's own state, a work's caches: never below them)
                let parts: Vec<&str> = rel.split('/').collect();
                let skip = parts[0].starts_with('.') || (parts.len() == 3 && parts[1] == ".capikoma" && !kept(&format!("{rel}/x/x")));
                if !skip {
                    stack.push(p);
                }
            } else if ft.is_file() && kept(&rel) {
                if let Some(s) = stat(&p) {
                    out.insert(rel, s);
                }
            }
        }
    }
    out
}

/// What a pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Pass {
    pub uploaded: usize,
    pub bytes: u64,
    pub deleted: usize,
    pub failed: usize,
}

/// What the bucket holds, for Estado del servidor (health.rs).
#[derive(Debug, Default, Clone, Serialize)]
pub struct Status {
    /// Files and bytes the bucket holds (as we uploaded them).
    pub files: usize,
    pub bytes: u64,
    /// Of those, off the disk.
    pub evicted: usize,
    pub evicted_bytes: u64,
    /// What the last pass found waiting to go up (new or changed on disk).
    pub waiting: usize,
    pub waiting_bytes: u64,
    /// Whether the one-time move ([`Bucket::migrate`]) is done: before it, no pass runs.
    pub moved: bool,
}

/// What the one-time move has to send (a dry run) or sent.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Plan {
    /// Kept files on disk, and of them those already in the bucket (a move cut halfway goes on from there).
    pub files: usize,
    pub bytes: u64,
    pub done: usize,
    pub done_bytes: u64,
    /// Sent now (0 in a dry run), and failed (tried again by running it again).
    pub sent: usize,
    pub failed: usize,
}

/// Whether a chapter is in use now (someone has it open, a job or an agent is on it): never evicted then.
pub type InUse = dyn Fn(&str, &str) -> bool + Send + Sync;

/// Told a chapter's coming back: work, chapter, whether it's back.
pub type Told = Box<dyn Fn(&str, &str, bool) + Send + Sync>;

pub struct Bucket {
    root: PathBuf,
    /// The library's state folder: `bucket.json`, `bucket.log`, `bucket.moved`.
    state: PathBuf,
    remote: Box<dyn Remote>,
    man: Mutex<Manifest>,
    /// One fetch per chapter at a time.
    fetching: tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// One upload pass at a time.
    pass: tokio::sync::Mutex<()>,
    /// What the last pass found waiting to go up (files, bytes).
    waiting: Mutex<(usize, u64)>,
    /// The one-time move is done (`bucket.moved`): till then the server only looks, it writes nothing.
    moved: std::sync::atomic::AtomicBool,
    pub evict_days: u64,
    /// [`EVICT_MIN`] (tests: 0).
    pub evict_min: u64,
    /// Told when a chapter starts coming back from the bucket and when it's back (work, chapter, done).
    pub told: Mutex<Option<Told>>,
}

/// The log compacted into `bucket.json` once it has this many lines and more than the list has files.
const COMPACT_MIN: usize = 50_000;

impl Bucket {
    /// `state`: the library's state folder, where the list lives.
    pub fn new(root: PathBuf, state: &Path, remote: Box<dyn Remote>) -> Bucket {
        let man = Manifest::load(state);
        let moved = state.join("bucket.moved").exists();
        let evict_days = std::env::var("CAPIKOMA_STORE_EVICT_DAYS").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
        Bucket {
            root,
            state: state.to_path_buf(),
            remote,
            man: Mutex::new(man),
            fetching: Default::default(),
            pass: Default::default(),
            waiting: Default::default(),
            moved: moved.into(),
            evict_days,
            evict_min: EVICT_MIN,
            told: Mutex::new(None),
        }
    }

    fn moved(&self) -> bool {
        self.moved.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The changes since the last time appended to `bucket.log` (synced: after it, a crash keeps them); the log
    /// compacted into `bucket.json` when it grew past the list.
    fn flush(&self) {
        let mut m = self.man.lock().unwrap();
        let now = now_ms();
        for k in std::mem::take(&mut m.asked) {
            let t = m.opened.get(&k).copied().unwrap_or(now);
            m.rec(Op::Open { k, t });
        }
        if m.pending.is_empty() {
            return;
        }
        let log = self.state.join("bucket.log");
        let res = (|| -> std::io::Result<()> {
            use std::io::Write;
            std::fs::create_dir_all(&self.state)?;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
            f.write_all(&m.pending)?;
            f.sync_data()
        })();
        match res {
            Ok(()) => m.pending.clear(),
            Err(e) => {
                tracing::warn!("bucket: writing {} failed: {e}", log.display());
                return;
            }
        }
        if m.lines >= COMPACT_MIN.max(m.files.len()) {
            // (the whole list written, then the log emptied: a crash between them replays changes it already has, the same)
            let bytes = serde_json::to_vec(&*m).unwrap_or_default();
            match write_atomic(&self.state.join("bucket.json"), &bytes).and_then(|()| Ok(std::fs::write(&log, b"")?)) {
                Ok(()) => m.lines = 0,
                Err(e) => tracing::warn!("bucket: compacting the list failed: {e:#}"),
            }
        }
    }

    pub fn status(&self) -> Status {
        let m = self.man.lock().unwrap();
        let (waiting, waiting_bytes) = *self.waiting.lock().unwrap();
        let mut s = Status { waiting, waiting_bytes, moved: self.moved(), ..Default::default() };
        for e in m.files.values() {
            s.files += 1;
            s.bytes += e.size;
            if e.evicted {
                s.evicted += 1;
                s.evicted_bytes += e.size;
            }
        }
        s
    }

    /// One upload pass: what's new or changed on disk goes up, what's gone from disk (not evicted) is deleted there.
    /// Before the one-time move nothing: a pass never starts the whole library's upload by itself.
    pub async fn sync(&self) -> Pass {
        let _one = self.pass.lock().await;
        if !self.moved() {
            if !self.state.join("bucket.moved").exists() {
                return Pass::default();
            }
            // (the move just finished, by its command: its list read)
            *self.man.lock().unwrap() = Manifest::load(&self.state);
            self.moved.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let root = self.root.clone();
        let disk = tokio::task::spawn_blocking(move || walk(&root)).await.unwrap_or_default();
        let (up, gone): (Vec<String>, Vec<String>) = {
            let m = self.man.lock().unwrap();
            let up = disk.iter().filter(|(k, s)| m.files.get(*k).is_none_or(|e| (e.size, e.mtime) != **s)).map(|(k, _)| k.clone()).collect();
            let gone = m.files.iter().filter(|(k, e)| !e.evicted && !disk.contains_key(*k)).map(|(k, _)| k.clone()).collect();
            (up, gone)
        };
        let total: u64 = up.iter().filter_map(|k| disk.get(k)).map(|s| s.0).sum();
        *self.waiting.lock().unwrap() = (up.len(), total);
        let mut pass = Pass::default();
        let (sent, failed, bytes) = self.upload(&up).await;
        pass.uploaded = sent;
        pass.failed = failed;
        pass.bytes = bytes;
        // (what failed or changed while it was read waits for the next pass)
        *self.waiting.lock().unwrap() = (up.len() - sent, total.saturating_sub(bytes));
        // (most of the library missing at once is a disk that didn't answer, not people deleting: nothing deleted, said)
        let held = { self.man.lock().unwrap().files.len() };
        let gone = if gone.len() > 100 && gone.len() * 2 > held {
            tracing::warn!("bucket: {} of {held} files are missing from disk: not deleted from the bucket", gone.len());
            pass.failed += gone.len();
            vec![]
        } else {
            gone
        };
        for rel in gone {
            // (back on disk meanwhile, or brought back: not gone)
            if self.root.join(&rel).exists() {
                continue;
            }
            match self.remote.delete(&rel).await {
                Ok(()) => {
                    self.man.lock().unwrap().rec(Op::Del { k: rel });
                    pass.deleted += 1;
                }
                Err(e) => {
                    tracing::warn!("bucket: {e:#}");
                    pass.failed += 1;
                }
            }
        }
        self.flush();
        pass
    }

    /// These files (paths below the library) up: (sent, failed, bytes). What went up is written to the log every
    /// few seconds, so a cut keeps it.
    async fn upload(&self, up: &[String]) -> (usize, usize, u64) {
        let (mut sent, mut failed, mut bytes) = (0, 0, 0);
        let mut last_flush = std::time::Instant::now();
        for rel in up {
            let p = self.root.join(rel);
            let Some(before) = stat(&p) else { continue };
            let Ok(body) = tokio::fs::read(&p).await else { continue };
            // (written again while we read: the next pass takes it)
            if stat(&p) != Some(before) {
                continue;
            }
            match self.remote.put(rel, body).await {
                Ok(()) => {
                    self.man.lock().unwrap().put(rel, &Entry { size: before.0, mtime: before.1, evicted: false });
                    sent += 1;
                    bytes += before.0;
                }
                Err(e) => {
                    tracing::warn!("bucket: {e:#}");
                    failed += 1;
                }
            }
            if last_flush.elapsed() > Duration::from_secs(5) {
                self.flush();
                last_flush = std::time::Instant::now();
            }
        }
        (sent, failed, bytes)
    }

    /// The one-time move: every kept file on disk not yet in the bucket sent (a dry run only counts them). Cut, it
    /// goes on where it was. When nothing failed, `bucket.moved` is written and the server's passes start.
    pub async fn migrate(&self, dry_run: bool, progress: &(dyn Fn(&Plan) + Sync)) -> Result<Plan> {
        if self.moved() {
            bail!("the move is done already ({} exists)", self.state.join("bucket.moved").display());
        }
        let root = self.root.clone();
        let disk = tokio::task::spawn_blocking(move || walk(&root)).await?;
        let todo: Vec<String> = {
            let m = self.man.lock().unwrap();
            disk.iter().filter(|(k, s)| m.files.get(*k).is_none_or(|e| (e.size, e.mtime) != **s)).map(|(k, _)| k.clone()).collect()
        };
        let mut plan = Plan { files: disk.len(), bytes: disk.values().map(|s| s.0).sum(), ..Default::default() };
        plan.done = plan.files - todo.len();
        plan.done_bytes = plan.bytes - todo.iter().filter_map(|k| disk.get(k)).map(|s| s.0).sum::<u64>();
        if dry_run {
            return Ok(plan);
        }
        for chunk in todo.chunks(500) {
            let (sent, failed, _) = self.upload(chunk).await;
            self.flush();
            plan.sent += sent;
            plan.failed += failed;
            progress(&plan);
        }
        if plan.failed == 0 {
            write_atomic(&self.state.join("bucket.moved"), now_ms().to_string().as_bytes())?;
            self.moved.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(plan)
    }

    /// Off the disk: the chapters nobody asked for in `evict_days`, not in use, their files whose upload is confirmed
    /// (raws and small files stay). How many files and bytes left the disk.
    pub fn evict(&self, now: u64, in_use: &InUse) -> (usize, u64) {
        if !self.moved() {
            return (0, 0);
        }
        let limit = self.evict_days * 86_400_000;
        let mut by_chapter: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        let mut works: HashMap<String, Vec<String>> = HashMap::new();
        {
            let m = self.man.lock().unwrap();
            for rel in m.files.iter().filter(|(_, e)| !e.evicted && e.size >= self.evict_min).map(|(k, _)| k) {
                let Some((work, rest)) = rel.split_once('/') else { continue };
                if rest.starts_with("raw/") {
                    continue;
                }
                let chs = works.entry(work.to_string()).or_insert_with(|| chapters(&self.root.join(work)));
                let Some(ch) = chapter_of(rest, chs) else { continue };
                by_chapter.entry((work.to_string(), ch.to_string())).or_default().push(rel.clone());
            }
        }
        let (mut n, mut bytes) = (0, 0);
        for ((work, ch), files) in by_chapter {
            let last = {
                let m = self.man.lock().unwrap();
                let newest = files.iter().filter_map(|f| m.files.get(f)).map(|e| e.mtime).max().unwrap_or(0);
                m.opened.get(&format!("{work}/{ch}")).copied().unwrap_or(0).max(newest)
            };
            if now.saturating_sub(last) < limit || in_use(&work, &ch) {
                continue;
            }
            // (marked and saved before any is removed: a crash never leaves a removed file the next pass takes for deleted)
            let marked: Vec<String> = {
                let mut m = self.man.lock().unwrap();
                let mut marked = vec![];
                for rel in files {
                    let Some(e) = m.files.get(&rel).cloned() else { continue };
                    // (only what the bucket holds as it is on disk)
                    if stat(&self.root.join(&rel)) != Some((e.size, e.mtime)) {
                        continue;
                    }
                    m.put(&rel, &Entry { evicted: true, ..e.clone() });
                    n += 1;
                    bytes += e.size;
                    marked.push(rel);
                }
                if !marked.is_empty() {
                    m.rec(Op::Off { k: format!("{work}/{ch}"), on: true });
                }
                marked
            };
            if marked.is_empty() {
                continue;
            }
            self.flush();
            for rel in marked {
                let p = self.root.join(&rel);
                if let Err(e) = std::fs::remove_file(&p) {
                    tracing::warn!("bucket: evicting {}: {e}", p.display());
                }
            }
        }
        if n > 0 {
            tracing::info!("bucket: {n} files ({} MB) left the disk", bytes / 1_000_000);
        }
        (n, bytes)
    }

    /// The chapter on disk again, what of it left brought back from the bucket; its last use now. False: it was all here.
    pub async fn ensure(&self, work: &str, ch: &str) -> Result<bool> {
        if !self.moved() {
            return Ok(false);
        }
        let key = format!("{work}/{ch}");
        {
            let mut m = self.man.lock().unwrap();
            m.opened.insert(key.clone(), now_ms());
            m.asked.insert(key.clone());
            if !m.off.contains(&key) {
                return Ok(false);
            }
        }
        let lock = self.fetching.lock().await.entry(key.clone()).or_default().clone();
        let _one = lock.lock().await;
        let missing: Vec<(String, Entry)> = {
            let m = self.man.lock().unwrap();
            let chs = vec![ch.to_string()];
            m.files
                .iter()
                .filter(|(rel, e)| e.evicted && rel.strip_prefix(&format!("{work}/")).and_then(|r| chapter_of(r, &chs)).is_some())
                .map(|(r, e)| (r.clone(), e.clone()))
                .collect()
        };
        if missing.is_empty() {
            self.man.lock().unwrap().rec(Op::Off { k: key, on: false });
            self.flush();
            return Ok(false);
        }
        self.tell(work, ch, false);
        let res = self.fetch(&missing).await;
        if res.is_ok() {
            self.man.lock().unwrap().rec(Op::Off { k: key, on: false });
        }
        self.flush();
        self.tell(work, ch, true);
        res.map(|()| true)
    }

    /// Every chapter of `work` inside the folder `folder` brought back (before the folder moves: what's off the disk
    /// would stay under the old name). `folder` empty: the whole work (before it goes to the trash: there it has
    /// all its files, and the pass deletes them from the bucket as for any file gone from the disk).
    pub async fn ensure_folder(&self, work: &str, folder: &str) -> Result<()> {
        let inside = if folder.is_empty() { format!("{work}/") } else { format!("{work}/{folder}/") };
        let whole = if folder.is_empty() { None } else { Some(format!("{work}/{folder}")) };
        let off: Vec<String> = self.man.lock().unwrap().off.iter().filter(|k| k.starts_with(&inside) || Some(*k) == whole.as_ref()).cloned().collect();
        for k in off {
            self.ensure(work, &k[work.len() + 1..]).await?;
        }
        Ok(())
    }

    fn tell(&self, work: &str, ch: &str, done: bool) {
        if let Some(f) = self.told.lock().unwrap().as_ref() {
            f(work, ch, done);
        }
    }

    async fn fetch(&self, files: &[(String, Entry)]) -> Result<()> {
        use futures_util::stream::{self, StreamExt};
        let results: Vec<Result<()>> = stream::iter(files.iter().cloned())
            .map(|(rel, e)| async move {
                let p = self.root.join(&rel);
                let Some(body) = self.remote.get(&rel).await? else {
                    tracing::warn!("bucket: {rel} is not in the bucket: forgotten");
                    self.man.lock().unwrap().rec(Op::Del { k: rel });
                    return Ok(());
                };
                let mtime = std::time::UNIX_EPOCH + Duration::from_millis(e.mtime);
                let p2 = p.clone();
                tokio::task::spawn_blocking(move || -> Result<()> {
                    write_atomic(&p2, &body)?;
                    std::fs::File::options().write(true).open(&p2)?.set_modified(mtime)?;
                    Ok(())
                })
                .await??;
                self.man.lock().unwrap().put(&rel, &Entry { evicted: false, ..e });
                Ok(())
            })
            .buffer_unordered(8)
            .collect()
            .await;
        results.into_iter().find(Result::is_err).unwrap_or(Ok(()))
    }
}

/// Before a request that names a chapter (`p` and `ch` in its query): the chapter on disk, brought back from the
/// bucket if it left.
pub async fn layer(axum::extract::State(app): axum::extract::State<Arc<crate::App>>, req: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    if let Some(b) = &app.bucket {
        if let Some((p, ch)) = req.uri().query().and_then(chapter_in) {
            if let Err(e) = b.ensure(&p, &ch).await {
                tracing::warn!("bucket: bringing {p}/{ch} back: {e:#}");
                return crate::api::err(axum::http::StatusCode::SERVICE_UNAVAILABLE, NOT_BACK).into_response();
            }
        }
    }
    next.run(req).await
}

/// The work and chapter a query names, when both are there and well formed.
fn chapter_in(q: &str) -> Option<(String, String)> {
    let u = reqwest::Url::parse(&format!("http://q/?{q}")).ok()?;
    let get = |name: &str| u.query_pairs().find(|(k, v)| k == name && !v.is_empty()).map(|(_, v)| v.into_owned());
    let (p, ch) = (get("p")?, get("ch")?);
    (crate::library::safe_rel(&p).is_ok() && crate::library::safe_rel(&ch).is_ok() && !p.contains('/')).then_some((p, ch))
}

/// A bucket nobody configured: a dry run of the move counts without one.
struct Nowhere;

impl Remote for Nowhere {
    fn put<'a>(&'a self, _: &'a str, _: Vec<u8>) -> Fut<'a, ()> {
        Box::pin(async { bail!("no bucket configured") })
    }
    fn get<'a>(&'a self, _: &'a str) -> Fut<'a, Option<Vec<u8>>> {
        Box::pin(async { bail!("no bucket configured") })
    }
    fn delete<'a>(&'a self, _: &'a str) -> Fut<'a, ()> {
        Box::pin(async { bail!("no bucket configured") })
    }
}

/// The one-time move as a command: `capikoma --store-move <config> [--dry-run]`. One at a time (a lock on
/// `bucket.moving`); the server may run meanwhile (before `bucket.moved` it writes nothing of the list).
pub async fn move_command(root: &Path, state: &Path, dry_run: bool) -> Result<()> {
    let cfg = S3Cfg::from_env()?;
    if cfg.is_none() && !dry_run {
        bail!("CAPIKOMA_STORE_BUCKET is not set: nowhere to move to (--dry-run counts without it)");
    }
    std::fs::create_dir_all(state)?;
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(state.join("bucket.moving"))?;
    // SAFETY: flock on a file descriptor we own, released when `lock` drops or the process ends.
    #[cfg(unix)]
    if unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(&lock), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        bail!("another move is running on this library");
    }
    #[cfg(not(unix))]
    let _ = &lock;
    let remote: Box<dyn Remote> = match cfg {
        Some(c) => {
            println!("bucket {} at {}", c.bucket, c.endpoint);
            Box::new(S3::new(c))
        }
        None => Box::new(Nowhere),
    };
    let b = Bucket::new(root.to_path_buf(), state, remote);
    let gb = |b: u64| b as f64 / 1e9;
    let plan = b
        .migrate(dry_run, &|p| println!("sent {} of {} files ({} failed)", p.done + p.sent, p.files, p.failed))
        .await?;
    println!("on disk: {} files, {:.2} GB; already in the bucket: {} files, {:.2} GB", plan.files, gb(plan.bytes), plan.done, gb(plan.done_bytes));
    if dry_run {
        println!("to send: {} files, {:.2} GB (dry run: nothing sent)", plan.files - plan.done, gb(plan.bytes - plan.done_bytes));
    } else if plan.failed > 0 {
        println!("{} failed: run it again, it goes on from there", plan.failed);
    } else {
        println!("done: the server's passes start on their own");
    }
    Ok(())
}

/// The bucket of the environment, its upload and eviction loops started, or None (the disk alone).
pub fn start(root: &Path, state: &Path, in_use: Box<InUse>) -> Result<Option<Arc<Bucket>>> {
    let Some(cfg) = S3Cfg::from_env()? else { return Ok(None) };
    tracing::info!("bucket: {} at {}", cfg.bucket, cfg.endpoint);
    let b = Arc::new(Bucket::new(root.to_path_buf(), state, Box::new(S3::new(cfg))));
    let every = std::env::var("CAPIKOMA_STORE_SCAN_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(60u64);
    let b2 = b.clone();
    tokio::spawn(async move {
        let mut last_evict = 0;
        loop {
            let p = b2.sync().await;
            if p != Pass::default() {
                tracing::info!("bucket: {} uploaded ({} MB), {} deleted, {} failed", p.uploaded, p.bytes / 1_000_000, p.deleted, p.failed);
            }
            if now_ms().saturating_sub(last_evict) > 3_600_000 {
                last_evict = now_ms();
                // (the chapters' files' stats: short, done here between passes)
                b2.evict(now_ms(), &*in_use);
            }
            tokio::time::sleep(Duration::from_secs(every)).await;
        }
    });
    Ok(Some(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bucket as a map, for the rules (the real protocol: `s3_server` below).
    #[derive(Default, Clone)]
    pub struct Fake(pub Arc<Mutex<BTreeMap<String, Vec<u8>>>>, pub Arc<Mutex<bool>>);

    impl Remote for Fake {
        fn put<'a>(&'a self, key: &'a str, body: Vec<u8>) -> Fut<'a, ()> {
            Box::pin(async move {
                if *self.1.lock().unwrap() {
                    bail!("down");
                }
                self.0.lock().unwrap().insert(key.into(), body);
                Ok(())
            })
        }
        fn get<'a>(&'a self, key: &'a str) -> Fut<'a, Option<Vec<u8>>> {
            Box::pin(async move { Ok(self.0.lock().unwrap().get(key).cloned()) })
        }
        fn delete<'a>(&'a self, key: &'a str) -> Fut<'a, ()> {
            Box::pin(async move {
                self.0.lock().unwrap().remove(key);
                Ok(())
            })
        }
    }

    fn lib(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capikoma-bucket-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        for (f, b) in [
            ("w/raw/c1/p001.png", "raw1"),
            ("w/pages/c1/p001.psd", "psd1"),
            ("w/.capikoma/script/c1/p001.json", "guion"),
            ("w/.capikoma/history/c1/p001/1.psd", "v1"),
            ("w/.capikoma/render/es/c1/p001.png", "render"),
            ("w/.capikoma/cache/layers/c1/p001.json", "layers"),
            ("w/.capikoma/trash/1/raw/c9/x.png", "trash"),
            ("w/rules.yaml", "rules"),
            ("w/raw/c2/p001.png", "raw2"),
            ("w/pages/c2/p001.psd", "psd2"),
            (".capikoma/jobs.json", "[]"),
        ] {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        }
        d
    }

    /// A bucket on a library whose one-time move is done.
    fn bucket(root: &Path, fake: &Fake) -> Bucket {
        std::fs::write(root.join(".capikoma/bucket.moved"), "1").unwrap();
        let mut b = Bucket::new(root.to_path_buf(), &root.join(".capikoma"), Box::new(fake.clone()));
        b.evict_min = 0;
        b
    }

    const DAY: u64 = 86_400_000;
    fn later() -> u64 {
        now_ms() + 30 * DAY
    }

    #[test]
    fn what_goes_up() {
        assert!(kept("w/raw/c1/p001.png"));
        assert!(kept("w/pages/c1/p001.psd"));
        assert!(kept("w/.capikoma/history/c1/p001/1.psd"));
        assert!(kept("w/rules.yaml"));
        assert!(!kept("w/.capikoma/render/es/c1/p001.png"));
        assert!(!kept("w/.capikoma/cache/layers/c1/p001.json"));
        assert!(!kept("w/.capikoma/trash/1/raw/c9/x.png"));
        assert!(!kept("w/.capikoma/work/x.json"));
        assert!(!kept(".capikoma/jobs.json"));
        assert!(!kept(".trash/w-1/rules.yaml"));
        assert!(!kept("w/pages/c1/p001.tmp123"));
        assert_eq!(chapter_of("raw/vol/c1/p.png", &["vol".into(), "vol/c1".into()]), Some("vol/c1"));
        assert_eq!(chapter_of(".capikoma/render/es/c1/p.png", &["c1".into()]), Some("c1"));
        assert_eq!(chapter_of(".capikoma/script/c1/p.json", &["c1".into()]), Some("c1"));
        assert_eq!(chapter_of("rules.yaml", &["c1".into()]), None);
        assert_eq!(chapter_in("p=w&ch=vol%2Fc1&pg=p001"), Some(("w".into(), "vol/c1".into())));
        assert_eq!(chapter_in("p=w"), None);
        assert_eq!(chapter_in("p=w&ch=..%2Fx"), None);
        assert_eq!(amz_date(1_700_000_000), ("20231114".into(), "20231114T221320Z".into()));
        // RFC 4231 case 2
        assert_eq!(hex(&hmac(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
        let s = format!("{:?}", S3Cfg { endpoint: "e".into(), bucket: "b".into(), region: "auto".into(), key_id: "KEYID".into(), secret: "SECRET".into() });
        assert!(!s.contains("SECRET") && !s.contains("KEYID"));
    }

    #[tokio::test]
    async fn uploads_after_write_and_deletes_what_went() {
        let root = lib("up");
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        let p = b.sync().await;
        assert_eq!((p.uploaded, p.deleted, p.failed), (7, 0, 0));
        let keys: Vec<String> = fake.0.lock().unwrap().keys().cloned().collect();
        assert!(keys.contains(&"w/pages/c1/p001.psd".to_string()) && !keys.iter().any(|k| k.contains("render") || k.contains("cache") || k.contains("trash") || k.starts_with('.')), "{keys:?}");
        assert_eq!(b.sync().await, Pass::default(), "nothing new: nothing sent");
        // a save: the new bytes go up; a page removed: gone from the bucket too
        std::thread::sleep(Duration::from_millis(5));
        std::fs::write(root.join("w/pages/c1/p001.psd"), "psd1 saved").unwrap();
        std::fs::remove_file(root.join("w/pages/c2/p001.psd")).unwrap();
        let p = b.sync().await;
        assert_eq!((p.uploaded, p.deleted), (1, 1));
        assert_eq!(fake.0.lock().unwrap()["w/pages/c1/p001.psd"], b"psd1 saved");
        assert!(!fake.0.lock().unwrap().contains_key("w/pages/c2/p001.psd"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn a_folder_about_to_move_comes_back_first() {
        let root = lib("folder");
        for f in ["w/raw/vol/c3/p001.png", "w/pages/vol/c3/p001.psd"] {
            std::fs::create_dir_all(root.join(f).parent().unwrap()).unwrap();
            std::fs::write(root.join(f), "vol").unwrap();
        }
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        b.sync().await;
        assert_eq!(b.evict(later(), &|_, _| false).0, 5);
        b.ensure_folder("w", "vol").await.unwrap();
        assert!(root.join("w/pages/vol/c3/p001.psd").exists() && !root.join("w/pages/c1/p001.psd").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn a_disk_that_doesnt_answer_deletes_nothing() {
        let root = lib("gone");
        for i in 0..200 {
            std::fs::write(root.join(format!("w/raw/c1/x{i}.png")), "x").unwrap();
        }
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        assert_eq!(b.sync().await.uploaded, 207);
        std::fs::rename(root.join("w"), root.join(".w-unreadable")).unwrap();
        let p = b.sync().await;
        assert_eq!((p.deleted, p.failed), (0, 207));
        assert_eq!(fake.0.lock().unwrap().len(), 207, "the bucket keeps it all");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn a_restart_or_a_failure_in_the_middle_loses_nothing() {
        let root = lib("restart");
        let fake = Fake::default();
        *fake.1.lock().unwrap() = true;
        let b = bucket(&root, &fake);
        let p = b.sync().await;
        assert_eq!((p.uploaded, p.failed), (0, 7));
        assert_eq!((b.status().waiting, b.status().waiting_bytes), (7, 28), "what waits to go up, said");
        drop(b);
        // the server again, the bucket back: the same files go up
        *fake.1.lock().unwrap() = false;
        let b = bucket(&root, &fake);
        assert_eq!(b.sync().await.uploaded, 7);
        assert_eq!(b.status().waiting, 0);
        drop(b);
        // a restart after the uploads: nothing sent again
        let b = bucket(&root, &fake);
        assert_eq!(b.sync().await, Pass::default());
        assert_eq!(b.status().files, 7);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn eviction_waits_for_the_upload_the_days_and_nobody_on_it() {
        let root = lib("evict");
        let fake = Fake::default();
        let mut b = bucket(&root, &fake);
        // nothing uploaded yet: nothing leaves
        assert_eq!(b.evict(later(), &|_, _| false), (0, 0));
        b.sync().await;
        // too soon
        assert_eq!(b.evict(now_ms(), &|_, _| false).0, 0);
        // in use (open, a job, an agent)
        assert_eq!(b.evict(later(), &|_, _| true).0, 0);
        // changed after its upload: that file stays until it's up again
        std::thread::sleep(Duration::from_millis(5));
        std::fs::write(root.join("w/.capikoma/script/c1/p001.json"), "guion 2").unwrap();
        let (n, _) = b.evict(later(), &|_, ch| ch == "c2");
        assert_eq!(n, 2, "c1's PSD and version, not its raw, not the changed guion");
        assert!(root.join("w/raw/c1/p001.png").exists());
        assert!(!root.join("w/pages/c1/p001.psd").exists() && !root.join("w/.capikoma/history/c1/p001/1.psd").exists());
        assert!(root.join("w/.capikoma/script/c1/p001.json").exists() && root.join("w/pages/c2/p001.psd").exists() && root.join("w/rules.yaml").exists());
        // the next pass doesn't take an evicted file for a deleted one
        assert_eq!(b.sync().await.deleted, 0);
        assert!(fake.0.lock().unwrap().contains_key("w/pages/c1/p001.psd"));
        assert_eq!(b.status().evicted, 2);
        // the real size limit: a small PSD stays, a big one leaves
        std::fs::write(root.join("w/pages/c2/p001.psd"), vec![1u8; EVICT_MIN as usize]).unwrap();
        std::fs::write(root.join("w/pages/c2/p002.psd"), vec![1u8; EVICT_MIN as usize - 1]).unwrap();
        b.sync().await;
        b.evict_min = EVICT_MIN;
        assert_eq!(b.evict(later(), &|_, _| false), (1, EVICT_MIN));
        assert!(!root.join("w/pages/c2/p001.psd").exists() && root.join("w/pages/c2/p002.psd").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn fetch_on_read_brings_the_chapter_back_as_it_was() {
        let root = lib("fetch");
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        b.sync().await;
        let before = stat(&root.join("w/pages/c1/p001.psd")).unwrap();
        let told = Arc::new(Mutex::new(vec![]));
        let t2 = told.clone();
        *b.told.lock().unwrap() = Some(Box::new(move |w, c, done| t2.lock().unwrap().push(format!("{w}/{c} {done}"))));
        assert_eq!(b.evict(later(), &|_, _| false).0, 4);
        drop(b);
        // after a restart: the manifest knows what left
        let b = bucket(&root, &fake);
        *b.told.lock().unwrap() = Some(Box::new({
            let t = told.clone();
            move |w, c, done| t.lock().unwrap().push(format!("{w}/{c} {done}"))
        }));
        assert!(b.ensure("w", "c1").await.unwrap());
        assert_eq!(*told.lock().unwrap(), vec!["w/c1 false", "w/c1 true"]);
        assert_eq!(std::fs::read(root.join("w/pages/c1/p001.psd")).unwrap(), b"psd1");
        assert_eq!(stat(&root.join("w/pages/c1/p001.psd")), Some(before), "same size and time: not uploaded again");
        assert!(!root.join("w/pages/c2/p001.psd").exists(), "a chapter at a time");
        assert_eq!(b.sync().await, Pass::default());
        assert!(!b.ensure("w", "c1").await.unwrap(), "all here: nothing to fetch");
        // when it was asked for outlives a restart
        b.sync().await;
        let b = bucket(&root, &fake);
        // just opened: not evicted again before its days
        assert_eq!(b.evict(now_ms() + DAY, &|_, _| false).0, 0, "c1 just opened, c2 still off");
        assert_eq!(b.evict(later(), &|_, _| false).0, 3);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn the_list_is_a_log_kept_across_restarts_and_compacted() {
        let root = lib("log");
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        b.sync().await;
        assert_eq!(b.evict(later(), &|_, ch| ch == "c2").0, 3);
        b.ensure("w", "c2").await.unwrap();
        b.sync().await;
        let state = root.join(".capikoma");
        // (each change a line; the whole list never written while it's small)
        assert!(!state.join("bucket.json").exists());
        let log = std::fs::read_to_string(state.join("bucket.log")).unwrap();
        assert!(log.lines().count() >= 10 && log.contains(r#""op":"open","k":"w/c2""#), "{log}");
        // a crash in the middle of a line: that line left out, the rest read
        std::fs::write(state.join("bucket.log"), format!("{log}{{\"op\":\"put\",\"k\":\"w/x")).unwrap();
        let again = Manifest::load(&state);
        let m = b.man.lock().unwrap();
        assert_eq!((again.files.clone(), again.off.clone(), again.opened.get("w/c2")), (m.files.clone(), m.off.clone(), m.opened.get("w/c2")));
        drop(m);
        drop(b);
        // a long log goes into bucket.json, emptied after
        let b = bucket(&root, &fake);
        b.man.lock().unwrap().lines = COMPACT_MIN;
        b.man.lock().unwrap().asked.insert("w/c1".into());
        b.flush();
        assert!(state.join("bucket.json").exists());
        assert_eq!(std::fs::read(state.join("bucket.log")).unwrap().len(), 0);
        let again = Manifest::load(&state);
        assert_eq!(again.files, b.man.lock().unwrap().files);
        assert_eq!(again.files.values().filter(|e| e.evicted).count(), 3);
        assert_eq!(b.status().files, 7);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A bucket that refuses after `n` uploads.
    #[derive(Clone)]
    struct Cut(Fake, Arc<Mutex<usize>>);

    impl Remote for Cut {
        fn put<'a>(&'a self, key: &'a str, body: Vec<u8>) -> Fut<'a, ()> {
            Box::pin(async move {
                {
                    let mut n = self.1.lock().unwrap();
                    if *n == 0 {
                        bail!("cut");
                    }
                    *n -= 1;
                }
                self.0.put(key, body).await
            })
        }
        fn get<'a>(&'a self, key: &'a str) -> Fut<'a, Option<Vec<u8>>> {
            self.0.get(key)
        }
        fn delete<'a>(&'a self, key: &'a str) -> Fut<'a, ()> {
            self.0.delete(key)
        }
    }

    #[tokio::test]
    async fn the_one_time_move_goes_first_counts_in_a_dry_run_and_goes_on_after_a_cut() {
        let root = lib("move");
        let state = root.join(".capikoma");
        let fake = Fake::default();
        let new = |n: usize| {
            let mut b = Bucket::new(root.clone(), &state, Box::new(Cut(fake.clone(), Arc::new(Mutex::new(n)))));
            b.evict_min = 0;
            b
        };
        // before the move, the server's pass sends nothing, evicts nothing, writes nothing
        let b = new(100);
        assert_eq!(b.sync().await, Pass::default());
        assert_eq!(b.evict(later(), &|_, _| false), (0, 0));
        assert!(!b.ensure("w", "c1").await.unwrap());
        b.flush();
        assert!(fake.0.lock().unwrap().is_empty() && !state.join("bucket.log").exists());
        // the dry run: how many and how much, nothing sent
        let plan = b.migrate(true, &|_| {}).await.unwrap();
        assert_eq!((plan.files, plan.bytes, plan.done, plan.sent), (7, 4 + 4 + 5 + 2 + 5 + 4 + 4, 0, 0));
        assert!(fake.0.lock().unwrap().is_empty());
        // cut after 3 files: not moved, those 3 kept
        let b = new(3);
        let plan = b.migrate(false, &|_| {}).await.unwrap();
        assert_eq!((plan.sent, plan.failed), (3, 4));
        assert!(!state.join("bucket.moved").exists());
        drop(b);
        // run again: the other 4, then the passes start (the server running sees it on its next pass)
        let server = new(100);
        let b = new(100);
        assert_eq!(b.migrate(true, &|_| {}).await.unwrap().done, 3);
        let plan = b.migrate(false, &|_| {}).await.unwrap();
        assert_eq!((plan.done, plan.sent, plan.failed), (3, 4, 0));
        assert_eq!(fake.0.lock().unwrap().len(), 7);
        assert!(b.migrate(true, &|_| {}).await.is_err(), "done once");
        assert_eq!(server.sync().await, Pass::default(), "all there: nothing sent again");
        assert!(server.status().moved && server.status().files == 7);
        std::fs::write(root.join("w/rules.yaml"), "rules 2!").unwrap();
        assert_eq!(server.sync().await.uploaded, 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn a_work_to_the_trash_comes_back_whole_and_leaves_the_bucket() {
        let root = lib("trash");
        let fake = Fake::default();
        let b = bucket(&root, &fake);
        b.sync().await;
        assert_eq!(b.evict(later(), &|_, _| false).0, 4);
        // (organize.rs: the whole work back before it moves)
        b.ensure_folder("w", "").await.unwrap();
        assert!(root.join("w/pages/c1/p001.psd").exists() && root.join("w/pages/c2/p001.psd").exists());
        std::fs::create_dir_all(root.join(".trash")).unwrap();
        std::fs::rename(root.join("w"), root.join(".trash/w-1")).unwrap();
        let p = b.sync().await;
        assert_eq!((p.deleted, p.failed), (7, 0));
        assert!(fake.0.lock().unwrap().is_empty() && b.status().files == 0);
        assert!(root.join(".trash/w-1/pages/c1/p001.psd").exists(), "the trash has it all");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The real protocol against a local S3-compatible server (SeaweedFS or MinIO in Docker), never the real bucket:
    /// `CAPIKOMA_TEST_S3=http://host:port` with `CAPIKOMA_TEST_S3_KEY`/`_SECRET`, its bucket `capikoma-test` made.
    #[tokio::test]
    async fn s3_server() {
        let Ok(endpoint) = std::env::var("CAPIKOMA_TEST_S3") else {
            eprintln!("s3_server: CAPIKOMA_TEST_S3 not set, not run");
            return;
        };
        let s3 = S3::new(S3Cfg {
            endpoint,
            bucket: "capikoma-test".into(),
            region: "us-east-1".into(),
            key_id: std::env::var("CAPIKOMA_TEST_S3_KEY").unwrap_or_default(),
            secret: std::env::var("CAPIKOMA_TEST_S3_SECRET").unwrap_or_default(),
        });
        let root = lib("s3");
        std::fs::write(root.join("w/raw/c1/p 2 (ñ)+&.png"), vec![7u8; 3_000_000]).unwrap();
        std::fs::write(root.join(".capikoma/bucket.moved"), "1").unwrap();
        let mut b = Bucket::new(root.clone(), &root.join(".capikoma"), Box::new(s3));
        b.evict_min = 0;
        let p = b.sync().await;
        assert_eq!((p.uploaded, p.failed), (8, 0), "{p:?}");
        let s3 = &b.remote;
        assert_eq!(s3.get("w/raw/c1/p 2 (ñ)+&.png").await.unwrap().map(|v| v.len()), Some(3_000_000));
        assert_eq!(s3.get("w/.capikoma/script/c1/p001.json").await.unwrap().as_deref(), Some(&b"guion"[..]));
        assert_eq!(s3.get("w/nothing").await.unwrap(), None);
        assert_eq!(b.evict(later(), &|_, _| false).0, 4);
        assert!(b.ensure("w", "c1").await.unwrap() && b.ensure("w", "c2").await.unwrap());
        assert_eq!(std::fs::read(root.join("w/pages/c2/p001.psd")).unwrap(), b"psd2");
        std::fs::remove_dir_all(root.join("w")).unwrap();
        let p = b.sync().await;
        assert_eq!((p.deleted, p.failed), (8, 0));
        assert_eq!(b.remote.get("w/pages/c1/p001.psd").await.unwrap(), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
