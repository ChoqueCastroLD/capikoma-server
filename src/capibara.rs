//! Capibara Traductor is the only way in and who says what each person may do (docs of their API:
//! capibaratraductor's `docs/capikoma-api.md`), and where a scan's Capikoma balance is topped up from: the scan sends
//! money from its earnings there to Capikoma (`recargas`), and Capikoma charges its own balance on its own (credits.rs),
//! never calling Capibara for a charge. Its published works, chapters and pages have nothing to do with Capikoma's and
//! are never read; of its permissions only `puedeUsar`, `puedeGastar` and `habilitado` count here.
//!
//! Signing in is a code by mail through this server (`code`, `verify`); then `equipos` says the person's scans, asked at
//! sign-in and about every minute while they're connected, and the last answer is worked from for 15 minutes when
//! Capibara can't be reached (`standing`). Each work has a `scan`, in its server-side folder: a person opens the works of
//! the scans where they have `puedeUsar` and that are `habilitado`, and sees those of the one they're on; something paid
//! starts on a work only for someone with `puedeGastar` on its scan (api.rs `pay`). The top-ups are read every 30 s and
//! at once when someone opens their balance, each one grant by its id, the last one read kept on disk.
//!
//! Only this server holds a person's `sesion` and the service token: never in an answer, a log line, a job or an error.
//! A person's `Link` has no `Debug` and no `Serialize` to an answer on purpose.

use crate::api::{err, Access, ApiError};
use crate::store::now_ms;
use crate::App;
use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

type S = State<Arc<App>>;
type R = Result<Json<Value>, ApiError>;


/// Every route, once the last answer of `equipos` is too old to work from.
pub(crate) const CANT_CHECK: &str = "No se pudo comprobar tu acceso con Capibara Traductor. Intenta de nuevo en unos minutos.";
const NO_ACCOUNT: &str = "La clave de administrador no tiene cuenta de Capibara Traductor. Entra con tu cuenta.";

/// The scan every work from before scans belongs to (Capibara Originals).
const FIRST_SCAN: i64 = crate::credits::FIRST_SCAN;

/// How often the top-ups are read, and at most how often someone opening their balance reads them at once.
const RECARGAS_EVERY_SECS: u64 = 30;
const RECARGAS_NOW_MS: u64 = 3_000;
/// The most `recargas` lists in one answer.
const RECARGAS_PAGE: usize = 500;
/// The switch's one-time step waits this long after start: the old server is gone by then.
const SETTLE_AFTER_SECS: u64 = 120;

/// How often `equipos` is asked for someone connected.
const ASK_EVERY_MS: u64 = 60_000;
/// How long the last good answer is worked from when Capibara can't be reached.
const LAST_KNOWN_MS: u64 = 15 * 60_000;
/// Without an answer to work from, how soon it's asked again.
const ASK_AGAIN_MS: u64 = 5_000;
/// `api/scans` brings the balance fresh at most this often (after a charge, each minute's poll).
const ASK_FRESH_MS: u64 = 10_000;

/// One scan of a person (`equipos`), as the app reads it too: no session, no secret in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Scan {
    pub id: i64,
    #[serde(default)]
    pub nombre: String,
    /// Its address on Capibara (its finance page's link is made of it).
    #[serde(default)]
    pub slug: String,
    /// A scan with none is null.
    #[serde(default)]
    pub logo: Option<String>,
    #[serde(default)]
    pub habilitado: bool,
    #[serde(default, rename = "puedeUsar")]
    pub puede_usar: bool,
    #[serde(default, rename = "puedeGastar")]
    pub puede_gastar: bool,
    /// May upload and sync chapters from Capikoma (Capibara's own «subir capítulos» in the scan's panel; publish.rs).
    #[serde(default, rename = "puedePublicar")]
    pub puede_publicar: bool,
    /// A Capikoma Group (groups.rs), not a scan of Capibara.
    #[serde(default, skip_serializing_if = "is_false")]
    pub grupo: bool,
    /// The person owns it.
    #[serde(default, rename = "esDueno", skip_serializing_if = "is_false")]
    pub dueno: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// The last good answer of `equipos`.
#[derive(Clone, Serialize, Deserialize)]
struct Team {
    at: u64,
    scans: Vec<Scan>,
}

/// A person's Capibara session (the only copy of its `sesion`, kept by the Bun server: server-ts/src/links.ts), and where
/// they're working.
#[derive(Clone, Serialize, Deserialize)]
struct Link {
    sesion: String,
    capibara_id: i64,
    username: String,
    #[serde(default)]
    avatar: String,
    /// The scan they're on.
    #[serde(default)]
    scan: Option<i64>,
    #[serde(default)]
    team: Option<Team>,
}

/// The Capibara sessions as the Bun server has them, and where each change of them goes.
pub struct Links {
    map: BTreeMap<u64, Link>,
    out: Option<tokio::sync::mpsc::UnboundedSender<BTreeMap<u64, Link>>>,
    bun: Option<crate::bunstate::Bun>,
}

impl Links {
    pub async fn connect(bun: &crate::bunstate::Bun) -> anyhow::Result<Links> {
        let map: BTreeMap<u64, Link> = bun.load("links").await?;
        tracing::info!("Capibara sessions from the Bun server: {}", map.len());
        Ok(Links { map, out: Some(bun.writer("links")), bun: Some(bun.clone()) })
    }

    /// Kept in this process only: for the tests.
    #[cfg(test)]
    pub fn here_only() -> Links {
        Links { map: BTreeMap::new(), out: None, bun: None }
    }
}

/// What the person may do now, from the last good answer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Known {
    pub scans: Vec<Scan>,
    /// The scan they're on: the one remembered while it can be worked in, else the first that can.
    pub current: Option<i64>,
}

/// Which way a signed-in person goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Gate {
    In,
    /// No scan where they have `puedeUsar`: the permission is their scan's owner's to give.
    NoPermission,
    /// A Capikoma account in no Group: they make one.
    NoGroup,
}

impl Gate {
    fn wire(self) -> &'static str {
        match self {
            Gate::In => "in",
            Gate::NoPermission => "no_permission",
            Gate::NoGroup => "no_group",
        }
    }
}

/// Where a session stands.
pub(crate) enum Standing {
    /// No Capibara session behind it, or Capibara ended it.
    Gone,
    /// No good answer in the last 15 minutes: nothing can be said of what they may do.
    Unknown,
    Known(Known),
}

fn usable(s: &Scan) -> bool {
    s.puede_usar
}

fn gate_of(scans: &[Scan]) -> Gate {
    if !scans.iter().any(usable) { Gate::NoPermission } else { Gate::In }
}

fn current_of(scans: &[Scan], remembered: Option<i64>) -> Option<i64> {
    remembered.filter(|id| scans.iter().any(|s| s.id == *id && usable(s))).or_else(|| scans.iter().find(|s| usable(s)).map(|s| s.id))
}

/// `equipos`' answer as the scans it lists (one that can't be read is left out).
fn scans_of(v: &Value) -> Vec<Scan> {
    // (Capikoma is open to every scan since 2026-11-12: Capibara's `habilitado` no longer keeps anyone waiting)
    v["scans"].as_array().into_iter().flatten().filter_map(|s| serde_json::from_value::<Scan>(s.clone()).ok()).map(|s| Scan { habilitado: true, ..s }).collect()
}

/// Where a scan's top-up is made: CAPIBARA_RECARGA_URL with its `{slug}` and `{id}` (Capibara's finance page of the scan).
fn recarga_url(template: &str, s: &Scan) -> String {
    let slug: String = s.slug.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
    template.replace("{slug}", &slug).replace("{id}", &s.id.to_string())
}

/// Capibara's finance page of a scan, its "Enviar a Capikoma" form open with US$5 written (their docs, section 5);
/// CAPIBARA_RECARGA_URL changes it.
const RECARGA_URL: &str = "https://capibaratraductor.com/{slug}/admin/finance?capikoma=recargar&monto=5";

/// What the app is told of a person: their scans, the one they're on and which way they go. A scan where they have
/// `puedeGastar` says its Capikoma balance (`saldoUsd`, from `left` of its wallet) and where to top it up
/// (`recargaUrl`, from `template`); the earnings on Capibara never.
fn view_of(k: &Known, own: bool, left: &dyn Fn(&str) -> f64, template: &str) -> Value {
    let scans: Vec<Value> = k
        .scans
        .iter()
        .map(|s| {
            let mut v = json!(s);
            if s.puede_gastar {
                v["saldoUsd"] = json!(left(&crate::credits::scan_wallet(s.id)));
                // (a Group's balance is topped up by Capikoma's operators: no page for it yet)
                if !s.grupo {
                    v["recargaUrl"] = json!(recarga_url(template, s));
                }
            }
            v
        })
        .collect();
    let gate = match gate_of(&k.scans) {
        Gate::NoPermission if own => Gate::NoGroup,
        g => g,
    };
    json!({"scans": scans, "scan": k.current, "gate": gate.wire()})
}

/// The works of `scans`, the map of `work: scan` given.
fn works_in(map: &HashMap<String, i64>, scans: &HashSet<i64>) -> HashSet<String> {
    map.iter().filter(|(_, s)| scans.contains(s)).map(|(w, _)| w.clone()).collect()
}

/// What `<work>/.capikoma/scan.json` says: `{"scan": 12}` a Capibara scan, `{"group": 3}` a Group (as scan -3).
pub(crate) fn read_work_scan(dir: &Path) -> Option<i64> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join(".capikoma").join("scan.json")).ok()?).ok()?;
    v["scan"].as_i64().filter(|s| *s > 0).or_else(|| v["group"].as_u64().filter(|g| *g > 0).map(crate::groups::scan_id))
}

fn write_work_scan(dir: &Path, scan: i64) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir.join(".capikoma"))?;
    let v = match crate::groups::group_of(scan) {
        Some(g) => json!({"group": g}),
        None => json!({"scan": scan}),
    };
    crate::store::write_atomic(&dir.join(".capikoma").join("scan.json"), v.to_string().as_bytes())
}

/// The folders of every work of the library, the archived ones too (the same rule as `library::list_projects`).
pub(crate) fn work_dirs(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = vec![];
    for parent in [root.to_path_buf(), root.join("_archived")] {
        let Ok(rd) = std::fs::read_dir(parent) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with(['.', '_']) && e.path().join("raw").is_dir() {
                out.push((name, e.path()));
            }
        }
    }
    out
}

/// One-time at start (remove after 2026-12-01): every work with no scan gets Capibara Originals', banks and archived works
/// too; `state/works_have_scans` says it's done, and a work with no scan after that is seen only with the administrator's
/// password.
fn scans_for_old_works(root: &Path, state: &Path) {
    let mark = state.join("works_have_scans");
    if mark.exists() {
        return;
    }
    let mut n = 0;
    for (name, dir) in work_dirs(root) {
        if read_work_scan(&dir).is_none() {
            match write_work_scan(&dir, FIRST_SCAN) {
                Ok(()) => n += 1,
                Err(e) => tracing::error!("one-time: scan of {name}: {e}"),
            }
        }
    }
    if let Err(e) = std::fs::write(&mark, b"1") {
        tracing::error!("one-time: {}: {e}", mark.display());
    }
    tracing::info!("one-time: {n} work(s) put in scan {FIRST_SCAN}");
}

/// Capibara's answer, read by its error types.
enum Said {
    Yes(Value),
    No { kind: String },
    Unavailable,
}

/// The top-ups' reader, as it last went: when it last tried, when it last read them well (ms, 0: never) and what the
/// last failure was (empty after a good reading).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecargasRead {
    pub tried_at: u64,
    pub ok_at: u64,
    pub error: String,
}

/// The one place Capibara is called from, and what is kept for it.
pub struct Capibara {
    root: PathBuf,
    dir: PathBuf,
    http: reqwest::Client,
    links: Mutex<BTreeMap<u64, Link>>,
    /// Where a change of `links` goes: the task that sends them to the Bun server (none in tests).
    links_out: Option<tokio::sync::mpsc::UnboundedSender<BTreeMap<u64, Link>>>,
    /// The Bun server, to read the links again when it changed them (a sign-in it answered).
    links_bun: Option<crate::bunstate::Bun>,
    /// One reading of the top-ups at a time, and when one was last asked for at once.
    reading: tokio::sync::Mutex<()>,
    recargas_at: Mutex<u64>,
    /// How the top-ups' readings go, for the operators (health.rs).
    recargas_read: Mutex<RecargasRead>,
    /// When `equipos` was last asked for each person, so it's asked once however many requests come together.
    asked: Mutex<HashMap<u64, u64>>,
    /// Each work's scan (`<work>/.capikoma/scan.json`), read at start and set where a work is made.
    work_scans: RwLock<HashMap<String, i64>>,
    /// CAPIKOMA_OPERATORS as last read, and when.
    operators: Mutex<(u64, HashSet<i64>)>,
    /// Capikoma's own Groups: read with the scans wherever access is decided.
    pub(crate) groups: crate::groups::Groups,
}


fn read_list<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    #[cfg(unix)]
    if path.exists() {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    crate::store::read_json(path)
}

fn read_answer(status: u16, body: &[u8]) -> Said {
    let v: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    if status == 429 || status == 401 {
        let kind = v["errorType"].as_str().unwrap_or(if status == 429 { "demasiados_intentos" } else { "no_autorizado" }).to_string();
        return Said::No { kind };
    }
    if status >= 500 {
        return Said::Unavailable;
    }
    if v["status"] == true {
        return Said::Yes(v);
    }
    if v["status"] == false {
        return Said::No { kind: v["errorType"].as_str().unwrap_or("").to_string() };
    }
    Said::Unavailable
}

impl Capibara {
    pub fn new(root: &Path, state_dir: &Path, groups: crate::groups::Groups, links: Links) -> Capibara {
        scans_for_old_works(root, state_dir);
        let work_scans = work_dirs(root).into_iter().filter_map(|(n, d)| read_work_scan(&d).map(|s| (n, s))).collect();
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(15)).redirect(reqwest::redirect::Policy::none()).build().expect("http client");
        Capibara {
            root: root.to_path_buf(),
            dir: state_dir.to_path_buf(),
            http,
            links: Mutex::new(links.map),
            links_out: links.out,
            links_bun: links.bun,
            reading: tokio::sync::Mutex::new(()),
            recargas_at: Mutex::new(0),
            recargas_read: Mutex::default(),
            asked: Mutex::new(HashMap::new()),
            work_scans: RwLock::new(work_scans),
            operators: Mutex::new((0, HashSet::new())),
            groups,
        }
    }

    fn setting(&self, name: &str) -> Option<String> {
        if let Ok(v) = std::env::var(name) {
            if !v.trim().is_empty() {
                return Some(v.trim().to_string());
            }
        }
        // (`KEY=VALUE` lines, read each time: a file installed later counts without a restart)
        let text = std::fs::read_to_string(self.root.join(".capibara_service")).ok()?;
        text.lines().find_map(|l| {
            let l = l.trim().strip_prefix("export ").unwrap_or(l.trim());
            let (k, v) = l.split_once('=')?;
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
            (k.trim() == name && !v.is_empty()).then(|| v.to_string())
        })
    }

    fn conf(&self) -> Option<(String, String)> {
        let url = self.setting("CAPIBARA_API_URL")?;
        let token = self.setting("CAPIKOMA_SERVICIO_TOKEN")?;
        Some((url.trim_end_matches('/').to_string(), token))
    }

    pub(crate) fn configured(&self) -> bool {
        self.conf().is_some()
    }

    /// What a call to Capibara's public API v1 on a person's behalf needs (publish.rs): its address, the service token
    /// and the person's session. None: not configured, or the person has no Capibara session.
    pub(crate) fn v1_auth(&self, user: u64) -> Option<(String, String, String)> {
        let (_, token) = self.conf()?;
        let url = self.setting("CAPIBARA_V1_URL").unwrap_or_else(|| "https://capibaratraductor.com/api/v1".into());
        let sesion = self.link_of(user)?.sesion;
        Some((url.trim_end_matches('/').to_string(), token, sesion))
    }

    /// A call to Capibara. `None`: not configured.
    async fn call(&self, get: bool, path: &str, sesion: Option<&str>, ip: Option<&str>, body: Option<&Value>) -> Option<Said> {
        let (url, token) = self.conf()?;
        let url = format!("{url}{path}");
        let mut req = if get { self.http.get(&url) } else { self.http.post(&url) }.bearer_auth(token);
        if let Some(s) = sesion {
            req = req.header("X-Capikoma-Sesion", s);
        }
        if let Some(ip) = ip {
            req = req.header("X-Capikoma-Ip", ip);
        }
        if let Some(b) = body {
            req = req.json(b);
        }
        Some(match req.send().await {
            Ok(r) => {
                let status = r.status().as_u16();
                match r.bytes().await {
                    Ok(b) => read_answer(status, &b),
                    Err(_) => Said::Unavailable,
                }
            }
            Err(e) => {
                tracing::warn!("capibara: {path} unreachable: {}", e.without_url());
                Said::Unavailable
            }
        })
    }

    /// Someone signed in through the Bun server (server-ts/src/routes.ts; it joined the Groups that invited their email):
    /// the links and the Groups read again from it, the person's scans asked of Capibara.
    /// The scan a person is on, as the Bun server's `api/scan` leaves it: for the tests.
    #[cfg(test)]
    pub(crate) fn choose_for_test(&self, user: u64, scan: i64) {
        self.change_link(user, |l| l.scan = Some(scan));
    }

    /// The links read again from the Bun server (it changed them: a sign-in, Salir en todos los equipos).
    pub(crate) async fn links_changed(&self) -> anyhow::Result<()> {
        if let Some(b) = &self.links_bun {
            let map: BTreeMap<u64, Link> = b.load("links").await?;
            *self.links.lock().unwrap_or_else(|e| e.into_inner()) = map;
        }
        Ok(())
    }

    /// `own`: an account made with a Capikoma code (no Capibara account): no scans to ask for.
    pub(crate) async fn signed_in_elsewhere(&self, user: u64, own: bool) -> anyhow::Result<()> {
        self.links_changed().await?;
        self.groups.reload().await?;
        if !own {
            self.ask_team(user).await;
        }
        Ok(())
    }

    fn link_of(&self, user: u64) -> Option<Link> {
        self.links.lock().unwrap_or_else(|e| e.into_inner()).get(&user).cloned()
    }

    /// The links as they are now, sent to the Bun server (by its task, in order).
    fn keep_links(&self, links: &BTreeMap<u64, Link>) {
        if self.links_out.as_ref().is_some_and(|out| out.send(links.clone()).is_err()) {
            tracing::error!("capibara: the task that keeps the links stopped");
        }
    }

    fn drop_link(&self, user: u64) {
        let mut links = self.links.lock().unwrap_or_else(|e| e.into_inner());
        if links.remove(&user).is_some() {
            self.keep_links(&links);
        }
    }

    fn change_link(&self, user: u64, f: impl FnOnce(&mut Link)) {
        let mut links = self.links.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = links.get_mut(&user) {
            f(l);
            self.keep_links(&links);
        }
    }

    // ---- who may do what

    /// Whether `equipos` should be asked for `user` now: at most once each `gap`, however many requests come together.
    fn may_ask(&self, user: u64, now: u64, gap: u64) -> bool {
        let mut asked = self.asked.lock().unwrap_or_else(|e| e.into_inner());
        if asked.get(&user).is_some_and(|at| now.saturating_sub(*at) < gap) {
            return false;
        }
        asked.insert(user, now);
        true
    }

    /// What `equipos` said, kept. A session Capibara says is over goes; anything else that isn't an answer leaves the
    /// last good one where it is.
    fn note_team(&self, user: u64, now: u64, said: Option<Said>) {
        match said {
            Some(Said::Yes(v)) => self.change_link(user, |l| l.team = Some(Team { at: now, scans: scans_of(&v) })),
            Some(Said::No { kind, .. }) if kind == "sesion_vencida" => self.drop_link(user),
            Some(Said::No { kind, .. }) => tracing::warn!("capibara: equipos of account {user}: {kind}"),
            _ => {}
        }
    }

    async fn ask_team(&self, user: u64) {
        let Some(link) = self.link_of(user) else { return };
        let said = self.call(true, "/api/capikoma/equipos", Some(&link.sesion), None, None).await;
        self.note_team(user, now_ms(), said);
    }

    /// The last answer with the person's Groups after its scans, if it can still be worked from. A Capikoma account
    /// (no Capibara link) stands by its Groups alone.
    fn known(&self, user: u64, now: u64) -> Standing {
        let groups = self.groups.scans_of(user);
        let Some(link) = self.link_of(user) else {
            if !self.groups.is_own(user) {
                return Standing::Gone;
            }
            let current = current_of(&groups, self.groups.here(user));
            return Standing::Known(Known { scans: groups, current });
        };
        match link.team {
            Some(t) if now.saturating_sub(t.at) < LAST_KNOWN_MS => {
                let mut scans = t.scans;
                scans.extend(groups);
                let current = current_of(&scans, link.scan);
                Standing::Known(Known { scans, current })
            }
            _ => Standing::Unknown,
        }
    }

    /// Where a person stands, asking Capibara when it's time: the answer waited for only when there's none to work from.
    pub(crate) async fn standing(self: &Arc<Self>, user: u64) -> Standing {
        let now = now_ms();
        let Some(link) = self.link_of(user) else { return self.known(user, now) };
        match link.team.map(|t| now.saturating_sub(t.at)) {
            Some(age) if age < ASK_EVERY_MS => {}
            Some(age) if age < LAST_KNOWN_MS => {
                if self.may_ask(user, now, ASK_EVERY_MS) {
                    let me = self.clone();
                    tokio::spawn(async move { me.ask_team(user).await });
                }
            }
            _ => {
                if self.may_ask(user, now, ASK_AGAIN_MS) {
                    self.ask_team(user).await;
                }
            }
        }
        self.known(user, now_ms())
    }

    /// `Access` of a known person: the works of their usable scans, and those of the one they're on.
    pub(crate) fn access_of(&self, user: u64, k: &Known) -> Access {
        let map = self.work_scans.read().unwrap_or_else(|e| e.into_inner());
        let open: HashSet<i64> = k.scans.iter().filter(|s| usable(s)).map(|s| s.id).collect();
        let here = k.current.into_iter().collect();
        Access { user: Some(user), only: Some(Arc::new(works_in(&map, &open))), here: Some(Arc::new(works_in(&map, &here))), scan: k.current }
    }

    /// Where a person stands from the last answer, with nothing asked (`standing` refreshes it).
    pub(crate) fn access_standing(&self, user: u64) -> Standing {
        self.known(user, now_ms())
    }

    /// The access of what is checked again and again on one connection, from the last answer (the live events, an agent's
    /// calls): nothing when there's no answer to work from.
    pub(crate) fn access_now(&self, user: u64) -> Access {
        match self.known(user, now_ms()) {
            Standing::Known(k) => self.access_of(user, &k),
            _ => Access::nothing(user),
        }
    }

    /// Whether `project` is in the scan the person is on, from the last answer (a live event's filter: it runs often).
    pub(crate) fn shows(&self, user: u64, project: &str) -> bool {
        let Standing::Known(k) = self.known(user, now_ms()) else { return false };
        let Some(scan) = self.scan_of(project) else { return false };
        k.current == Some(scan)
    }

    /// A scan's name, as anyone's last `equipos` said it; a Group's, its own.
    pub(crate) fn scan_name(&self, scan: i64) -> Option<String> {
        if let Some(g) = crate::groups::group_of(scan) {
            return self.groups.get(g).map(|g| g.name);
        }
        let links = self.links.lock().unwrap_or_else(|e| e.into_inner());
        links.values().filter_map(|l| l.team.as_ref()).flat_map(|t| t.scans.iter()).find(|s| s.id == scan && !s.nombre.is_empty()).map(|s| s.nombre.clone())
    }

    /// The works of any scan (a PC in «Scans de Capibara» takes these).
    pub(crate) fn works_with_scan(&self) -> HashSet<String> {
        self.work_scans.read().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    /// The scan whose own font library a person uploads to: the one they're on, if they have `puedeUsar` there.
    pub(crate) fn font_scan(&self, user: u64) -> Option<i64> {
        let Standing::Known(k) = self.known(user, now_ms()) else { return None };
        let cur = k.current?;
        k.scans.iter().any(|s| s.id == cur && usable(s)).then_some(cur)
    }

    /// The work's scan, if it has one.
    pub(crate) fn scan_of(&self, project: &str) -> Option<i64> {
        self.work_scans.read().unwrap_or_else(|e| e.into_inner()).get(project).copied()
    }

    /// A new work's scan, on disk and in the map.
    pub(crate) fn set_work_scan(&self, root: &Path, project: &str, scan: i64) -> anyhow::Result<()> {
        write_work_scan(&root.join(project), scan)?;
        self.work_scans.write().unwrap_or_else(|e| e.into_inner()).insert(project.to_string(), scan);
        Ok(())
    }

    /// Whether this Capibara account is one of Capikoma's operators (CAPIKOMA_OPERATORS, ids by commas: Telemetría, loading
    /// credits, paying from `studio`). It opens no work beyond their scans.
    pub(crate) fn is_operator(&self, capibara_id: i64) -> bool {
        let now = now_ms();
        let mut o = self.operators.lock().unwrap_or_else(|e| e.into_inner());
        if o.0 == 0 || now.saturating_sub(o.0) > 30_000 {
            *o = (now, operators_in(&self.setting("CAPIKOMA_OPERATORS").unwrap_or_default()));
        }
        o.1.contains(&capibara_id)
    }

    /// A person's view for the app, as `auth/me` and `api/scans` tell it (`left`: a wallet's balance).
    pub(crate) fn view(&self, user: u64, left: &dyn Fn(&str) -> f64) -> Value {
        match self.known(user, now_ms()) {
            Standing::Known(k) => {
                view_of(&k, self.link_of(user).is_none(), left, &self.setting("CAPIBARA_RECARGA_URL").unwrap_or_else(|| RECARGA_URL.to_string()))
            }
            _ => json!({"scans": [], "scan": null, "gate": "unknown"}),
        }
    }


    // ---- top-ups (credits.rs): Capibara lists them, each is one grant to its scan's wallet

    /// Capibara's top-ups after the cursor, each one grant by its id, the cursor kept on disk after them. Capibara down or
    /// not configured: nothing changes, it's asked again later. -> how many were added now.
    pub(crate) async fn read_recargas(&self, credits: &crate::credits::Credits) -> usize {
        let _one = self.reading.lock().await;
        let mut total = 0;
        let failed = loop {
            let desde = crate::credits::read_cursor(&self.dir);
            let path = format!("/api/capikoma/recargas?desde={desde}&limite={RECARGAS_PAGE}");
            let v = match self.call(true, &path, None, None, None).await {
                Some(Said::Yes(v)) => v,
                Some(Said::No { kind, .. }) => {
                    tracing::warn!("capibara: recargas: {kind}");
                    break Some(format!("Capibara Traductor respondió: {kind}"));
                }
                Some(Said::Unavailable) => break Some("Capibara Traductor no responde".to_string()),
                // (no Capibara configured: nothing to read, nothing failed)
                None => return total,
            };
            let listed = v["recargas"].as_array().map_or(0, Vec::len);
            let (added, cursor) = crate::credits::apply_recargas(credits, &crate::credits::recargas_of(&v), desde);
            total += added;
            if cursor > desde {
                if let Err(e) = crate::credits::write_cursor(&self.dir, cursor) {
                    tracing::error!("capibara: the top-ups' cursor: {e}");
                    break Some("no se pudo guardar hasta dónde se leyó".to_string());
                }
            }
            // (a full page: there may be more)
            if listed < RECARGAS_PAGE || cursor <= desde {
                break None;
            }
        };
        let now = now_ms();
        let mut r = self.recargas_read.lock().unwrap_or_else(|e| e.into_inner());
        r.tried_at = now;
        match failed {
            None => {
                r.ok_at = now;
                r.error.clear();
            }
            Some(e) => r.error = e,
        }
        total
    }

    /// How the top-ups' readings go (health.rs).
    pub(crate) fn recargas_read(&self) -> RecargasRead {
        self.recargas_read.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Someone opened their balance or the scan's billing: the top-ups read at once, so one made a moment ago shows (at
    /// most every few seconds however many ask, and never waited for long).
    pub(crate) async fn recargas_now(&self, credits: &crate::credits::Credits) {
        if !self.configured() {
            return;
        }
        let now = now_ms();
        {
            let mut at = self.recargas_at.lock().unwrap_or_else(|e| e.into_inner());
            if now.saturating_sub(*at) < RECARGAS_NOW_MS {
                return;
            }
            *at = now;
        }
        let _ = tokio::time::timeout(std::time::Duration::from_secs(6), self.read_recargas(credits)).await;
    }

    /// One-time (remove after 2026-12-01): the translator's calls from before the switch that Capibara never answered (the
    /// charges waiting in `capibara_pending.json`, the calls of runs a stop cut in `capibara_runs.json`) charged here once,
    /// by their old keys; those `cobro` answered or refused are paid or set aside there and never charged here. Run a
    /// while after start, once the old server that ran beside this one during the deploy is gone. `cost`: a spend
    /// line's cost to us.
    pub(crate) fn settle_switch(&self, credits: &crate::credits::Credits, cost: &dyn Fn(&Value) -> f64) {
        let mark = self.dir.join("capibara_settled");
        if mark.exists() {
            return;
        }
        let keys_in = |name: &str| -> HashSet<String> {
            let text = std::fs::read_to_string(self.dir.join(name)).unwrap_or_default();
            text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|v| v["key"].as_str().map(str::to_string)).collect()
        };
        let mut answered = keys_in("capibara_charges.jsonl");
        answered.extend(keys_in("capibara_failed.jsonl"));
        let pending: Vec<Value> = read_list(&self.dir.join("capibara_pending.json"));
        let mut calls: Vec<(String, i64, f64)> = pending.iter().filter_map(|c| Some((c["key"].as_str()?.to_string(), c["scan"].as_i64()?, c["usd"].as_f64()?))).collect();
        let queued: HashSet<String> = calls.iter().map(|c| c.0.clone()).collect();
        let runs: BTreeMap<String, Value> = read_list(&self.dir.join("capibara_runs.json"));
        for r in runs.values() {
            let (Some(project), Some(chapter), Some(run), Some(scan)) = (r["project"].as_str(), r["chapter"].as_str(), r["run"].as_u64(), r["pay"]["scan"].as_i64()) else { continue };
            let rk = run_key(project, chapter, run);
            let text = work_dirs(&self.root).into_iter().find(|(n, _)| n == project).and_then(|(_, d)| std::fs::read_to_string(d.join(".capikoma").join("ai-spend.jsonl")).ok()).unwrap_or_default();
            for v in text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["run"].as_str() == Some(run.to_string().as_str())) {
                let ck = call_key(&rk, v["call"].as_str().unwrap_or(""));
                // (a charge over cobro's most went in pieces, `.1` the first)
                if !queued.contains(&ck) && !answered.contains(&format!("{ck}.1")) {
                    calls.push((ck, scan, cost(&v)));
                }
            }
        }
        let made = crate::credits::settle_unanswered(credits, &calls, &answered);
        let usd: f64 = made.iter().map(|g| -g.usd).sum();
        tracing::info!("one-time: {} translator call(s) Capibara never charged, US$ {usd:.2} charged here; {} already charged there", made.len(), answered.len());
        for f in ["capibara_pending.json", "capibara_runs.json"] {
            let p = self.dir.join(f);
            if p.exists() {
                if let Err(e) = std::fs::rename(&p, p.with_extension("json.switched")) {
                    tracing::error!("one-time: {f}: {e}");
                }
            }
        }
        if let Err(e) = std::fs::write(&mark, b"1") {
            tracing::error!("one-time: {}: {e}", mark.display());
        }
    }
    #[cfg(test)]
    pub(crate) fn age_team_for_test(&self, user: u64) {
        self.change_link(user, |l| {
            if let Some(t) = l.team.as_mut() {
                t.at = 0;
            }
        });
        self.asked.lock().unwrap().insert(user, now_ms());
    }

    #[cfg(test)]
    pub(crate) fn drop_person(&self, user: u64) {
        self.drop_link(user);
    }
}

/// `cobro`'s old key for a run (one-time, remove after 2026-12-01: the switch's step reads the charges made by it).
fn run_key(project: &str, chapter: &str, run: u64) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(project.as_bytes());
    h.update([0]);
    h.update(chapter.as_bytes());
    let hash: String = h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect();
    format!("trad:{hash}:{run}")
}

/// A call's old key: its run's and the call's own name (one-time, remove after 2026-12-01).
fn call_key(run_key: &str, call: &str) -> String {
    let call: String = call.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' }).collect();
    let room = 100usize.saturating_sub(run_key.len() + 1 + 3);
    if call.is_empty() {
        return run_key.to_string();
    }
    format!("{run_key}:{}", &call[..call.len().min(room)])
}

/// While the server lives: the top-ups read every 30 s (and at once when someone opens their balance), and once, a
/// while after start, the switch's one-time step.
pub fn start(app: &Arc<App>) {
    let app = app.clone();
    tokio::spawn(async move {
        let settle_at = std::time::Instant::now() + std::time::Duration::from_secs(SETTLE_AFTER_SECS);
        let mut settled = false;
        loop {
            app.capibara.read_recargas(&app.credits).await;
            if !settled && std::time::Instant::now() >= settle_at {
                let a = app.clone();
                app.capibara.settle_switch(&app.credits, &move |v| crate::api::line_usd(&a, v));
                settled = true;
            }
            tokio::time::sleep(std::time::Duration::from_secs(RECARGAS_EVERY_SECS)).await;
        }
    });
}

// ---- the app's routes

fn operators_in(text: &str) -> HashSet<i64> {
    text.split([',', ' ']).filter_map(|t| t.trim().parse().ok()).collect()
}

/// `GET /api/scans`: the person's scans fresh, the one they're on, each balance with the top-ups just made. Reached each
/// minute while connected, after a paid run and when the app comes back from Recargar.
pub(crate) async fn scans(State(app): S, access: Access) -> R {
    let user = access.user.ok_or_else(|| err(StatusCode::FORBIDDEN, NO_ACCOUNT))?;
    if app.capibara.may_ask(user, now_ms(), ASK_FRESH_MS) {
        app.capibara.ask_team(user).await;
    }
    app.capibara.recargas_now(&app.credits).await;
    Ok(Json(app.capibara.view(user, &crate::api::wallet_left(&app))))
}

/// Fixtures of a person's Capibara state, filled in directly (no server is involved): what `verify` and `equipos` leave.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// A scan the person can work in.
    pub(crate) fn scan(id: i64) -> Scan {
        Scan { id, nombre: format!("Scan {id}"), slug: format!("scan-{id}"), logo: None, habilitado: true, puede_usar: true, puede_gastar: true, puede_publicar: false, grupo: false, dueno: false }
    }

    /// The server closed (sign-in required) pointing nowhere: a person's answer comes from the fixture, nothing is called.
    pub(crate) fn close_server(root: &Path) {
        std::fs::write(root.join(".capibara_service"), "CAPIBARA_API_URL=http://127.0.0.1:9\nCAPIKOMA_SERVICIO_TOKEN=test-token\n").unwrap();
    }

    pub(crate) struct Person {
        pub user: crate::accounts::User,
        pub session: String,
    }

    /// A person signed in with these scans, the first one current.
    pub(crate) fn person(app: &App, capibara_id: i64, name: &str, scans: Vec<Scan>) -> Person {
        let (user, session) = futures_util::FutureExt::now_or_never(app.accounts.sign_in(capibara_id, name, "")).expect("the accounts are this process's in tests").unwrap();
        let mut links = app.capibara.links.lock().unwrap();
        let scan = scans.first().map(|s| s.id);
        links.insert(user.id, Link { sesion: "sesion-de-prueba".into(), capibara_id, username: name.into(), avatar: String::new(), scan, team: Some(Team { at: now_ms(), scans }) });
        app.capibara.keep_links(&links);
        Person { user, session }
    }

    /// What the next good `equipos` would leave: their scans replaced.
    pub(crate) fn set_scans(app: &App, user: u64, scans: Vec<Scan>) {
        app.capibara.note_team(user, now_ms(), Some(Said::Yes(json!({"status": true, "scans": scans}))));
    }

    /// `Capibara::new` read the works' scans: for works made after it.
    pub(crate) fn put_work_in(app: &App, work: &str, scan: i64) {
        app.capibara.set_work_scan(&app.cfg.root, work, scan).unwrap();
    }

    /// An App on a fresh root, signed in by people (`.capibara_service` points nowhere: nothing is ever called), paid AI on
    /// (`python` and `page` for tests that run a stub translator).
    pub(crate) fn app_in(dir: &Path, tools: crate::config::Tools) -> Arc<crate::App> {
        let cfg = Arc::new(crate::config::Config { root: dir.to_path_buf(), fonts_dir: dir.join("fuentes"), base_path: String::new(), release_manifest: "http://127.0.0.1:9/latest.json".into(), paid_ai: true, tools, ..Default::default() });
        std::fs::create_dir_all(cfg.state_dir()).unwrap();
        close_server(dir);
        let (events, _) = tokio::sync::broadcast::channel(16);
        let queue = crate::jobs::Queue::new(cfg.clone(), events.clone());
        let warm = crate::warm::Warmer::new(cfg.clone(), queue.clone());
        Arc::new(crate::App {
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
            telemetry: Arc::new(crate::telemetry::Telemetry::new(&cfg.state_dir())),
            capibara: Arc::new(super::Capibara::new(dir, &cfg.state_dir(), crate::groups::Groups::here_only(), Links::here_only())),
            bucket: None,
            publish: Default::default(),
        })
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn root(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capibara-test-{tag}-{}-{}", std::process::id(), now_ms()));
        std::fs::create_dir_all(d.join(".capikoma")).unwrap();
        d
    }

    const SESION: &str = "SESSION-SECRET-eyJhbGciOi";

    fn cap(r: &Path) -> Capibara {
        Capibara::new(r, &r.join(".capikoma"), crate::groups::Groups::here_only(), Links::here_only())
    }

    fn link(c: &Capibara, user: u64) {
        c.links.lock().unwrap().insert(user, Link { sesion: SESION.into(), capibara_id: 123, username: "ana".into(), avatar: String::new(), scan: Some(12), team: Some(Team { at: now_ms(), scans: vec![testing::scan(12)] }) });
    }

    #[test]
    fn the_switch_charges_here_only_what_capibara_never_charged_and_only_once() {
        let r = root("settle");
        let st = r.join(".capikoma");
        std::fs::create_dir_all(r.join("w1/raw")).unwrap();
        std::fs::create_dir_all(r.join("w1/.capikoma")).unwrap();
        let rk = run_key("w1", "c01", 5);
        let (brief, p1, p2) = (call_key(&rk, "brief"), call_key(&rk, "p.p001"), call_key(&rk, "p.p002"));
        // (a run a stop cut: its brief answered by cobro, p.p001 waiting in the pending file, p.p002 never queued)
        let mut runs = serde_json::Map::new();
        runs.insert(rk.clone(), json!({"pay": {"autorizacion": "a", "scan": 12, "scan_name": "S", "model": "m", "nota": "n", "user": 1}, "project": "w1", "chapter": "c01", "run": 5}));
        std::fs::write(st.join("capibara_runs.json"), Value::Object(runs).to_string()).unwrap();
        std::fs::write(st.join("capibara_pending.json"), json!([{"key": p1, "autorizacion": "a", "scan": 12, "scan_name": "S", "usd": 0.25, "modelo": "m", "nota": "n", "project": "w1", "chapter": "c01", "run": 5, "tries": 1, "next": 0}]).to_string()).unwrap();
        std::fs::write(st.join("capibara_charges.jsonl"), format!("{}\n", json!({"key": brief, "scan": 12, "usd": 0.5}))).unwrap();
        let lines = [json!({"run": "5", "call": "brief", "usd": 0.5, "wallet": "capibara"}), json!({"run": "5", "call": "p.p001", "usd": 0.25, "wallet": "capibara"}), json!({"run": "5", "call": "p.p002", "usd": 0.1, "wallet": "capibara"}), json!({"run": "9", "call": "brief", "usd": 3.0, "wallet": "capibara"})];
        std::fs::write(r.join("w1/.capikoma/ai-spend.jsonl"), lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
        let c = cap(&r);
        let credits = crate::credits::Credits::here();
        let cost = |v: &Value| v["usd"].as_f64().unwrap_or(0.0);
        c.settle_switch(&credits, &cost);
        let charged: Vec<_> = credits.grants().into_iter().map(|g| (g.key, g.usd)).collect();
        assert_eq!(charged.len(), 2, "p.p001 and p.p002, never the brief cobro charged nor another run's: {charged:?}");
        assert!((credits.added()["scan:12"] + 0.7).abs() < 1e-9, "(0.25 + 0.1) × 2");
        assert!(!st.join("capibara_pending.json").exists() && st.join("capibara_settled").exists());
        // (once: a second start does nothing, even with the files put back)
        std::fs::rename(st.join("capibara_pending.json.switched"), st.join("capibara_pending.json")).unwrap();
        c.settle_switch(&credits, &cost);
        assert_eq!(credits.grants().len(), 2);
        assert!(p2.starts_with(&rk));
    }

    // ---- scans: pure decisions on `equipos`' answer, no server

    fn scan_of(id: i64, habilitado: bool, puede_usar: bool) -> Scan {
        Scan { habilitado, puede_usar, ..testing::scan(id) }
    }

    #[test]
    fn which_way_a_person_goes_and_the_scan_they_start_on() {
        assert_eq!(gate_of(&[]), Gate::NoPermission);
        assert_eq!(gate_of(&[scan_of(1, true, false)]), Gate::NoPermission, "only puedeGastar: no entry");
        assert_eq!(gate_of(&[scan_of(1, false, true), scan_of(2, false, true)]), Gate::In, "nobody waits: Capikoma is open to every scan");
        assert_eq!(gate_of(&[scan_of(1, false, true), scan_of(2, true, true)]), Gate::In);
        let list = [scan_of(1, false, true), scan_of(2, true, true), scan_of(3, true, true)];
        assert_eq!(current_of(&list, None), Some(1), "the first usable");
        assert_eq!(current_of(&list, Some(3)), Some(3), "remembered");
        assert_eq!(current_of(&list, Some(1)), Some(1), "remembered, whatever Capibara's habilitado said");
        assert_eq!(current_of(&list, Some(9)), Some(1), "remembered but gone");
        assert_eq!(current_of(&[], Some(3)), None);
    }

    #[test]
    fn equipos_is_read_by_its_exact_shape() {
        let v = json!({"status": true, "usuario": {"id": 123, "username": "ana", "avatar": "https://x/a.webp"}, "scans": [
            {"id": 12, "slug": "mi-scan", "nombre": "Mi Scan", "logo": "https://x/l", "habilitado": true, "esDueno": true, "puedeUsar": true, "puedeGastar": true, "disponibleUsd": 3.456, "disponibleCreditos": 3456},
            {"id": 13, "slug": "otro", "nombre": "Otro", "logo": null, "habilitado": false, "esDueno": false, "puedeUsar": true, "puedeGastar": false, "disponibleUsd": null, "disponibleCreditos": null},
        ]});
        let scans = scans_of(&v);
        assert_eq!(scans.len(), 2, "{scans:?}");
        assert_eq!((scans[0].id, scans[0].slug.as_str(), scans[0].habilitado), (12, "mi-scan", true));
        assert_eq!((scans[1].puede_gastar, scans[1].habilitado), (false, true), "habilitado: false keeps nobody waiting any more");
    }

    #[test]
    fn a_permission_removed_shows_at_the_next_good_answer_and_never_before() {
        let r = root("team");
        let c = cap(&r);
        link(&c, 7);
        // (Capibara unreachable or 5xx: the last known answer holds)
        c.note_team(7, now_ms(), Some(Said::Unavailable));
        c.note_team(7, now_ms(), None);
        assert!(matches!(c.known(7, now_ms()), Standing::Known(_)));
        // (another refusal changes nothing either)
        c.note_team(7, now_ms(), Some(Said::No { kind: "no_autorizado".into() }));
        let Standing::Known(k) = c.known(7, now_ms()) else { panic!() };
        assert_eq!(k.current, Some(12));
        // (the next good answer rules)
        c.note_team(7, now_ms(), Some(Said::Yes(json!({"status": true, "scans": []}))));
        let Standing::Known(k) = c.known(7, now_ms()) else { panic!() };
        assert_eq!(gate_of(&k.scans), Gate::NoPermission);
        assert_eq!(k.current, None);
    }

    #[test]
    fn the_last_answer_holds_for_fifteen_minutes_then_says_it_cannot_tell() {
        let r = root("age");
        let c = cap(&r);
        link(&c, 7);
        let at = c.link_of(7).unwrap().team.unwrap().at;
        assert!(matches!(c.known(7, at + LAST_KNOWN_MS - 1), Standing::Known(_)));
        assert!(matches!(c.known(7, at + LAST_KNOWN_MS), Standing::Unknown));
        assert!(matches!(c.known(8, at), Standing::Gone), "no session behind it");
    }

    #[test]
    fn sesion_vencida_ends_it() {
        let r = root("over");
        let c = cap(&r);
        link(&c, 7);
        c.note_team(7, now_ms(), Some(Said::No { kind: "sesion_vencida".into() }));
        assert!(matches!(c.known(7, now_ms()), Standing::Gone));
    }

    #[test]
    fn equipos_is_asked_once_however_many_requests_come_together() {
        let r = root("once");
        let c = cap(&r);
        let now = 1_000_000;
        assert!(c.may_ask(7, now, ASK_EVERY_MS));
        assert!(!c.may_ask(7, now + 5, ASK_EVERY_MS), "at once");
        assert!(!c.may_ask(7, now + ASK_EVERY_MS - 1, ASK_EVERY_MS));
        assert!(c.may_ask(7, now + ASK_EVERY_MS, ASK_EVERY_MS));
        assert!(c.may_ask(8, now, ASK_EVERY_MS), "per person");
    }

    #[test]
    fn a_work_with_no_scan_opens_for_nobody_and_every_scan_of_theirs_opens() {
        let r = root("works");
        let c = cap(&r);
        for (w, s) in [("a", 12), ("b", 13), ("c", 14)] {
            std::fs::create_dir_all(r.join(w).join("raw")).unwrap();
            c.set_work_scan(&r, w, s).unwrap();
        }
        std::fs::create_dir_all(r.join("nada").join("raw")).unwrap();
        let k = Known { scans: vec![testing::scan(12), scan_of(13, false, true), scan_of(14, true, false)], current: Some(12) };
        let a = c.access_of(7, &k);
        assert!(a.ok("a") && a.shown("a"));
        assert!(a.ok("b"), "a scan Capibara still says waiting opens: nobody waits");
        assert!(!a.ok("c"), "only puedeGastar there");
        assert!(!a.ok("nada") && !a.shown("nada"), "no scan: nobody");
        let two = Known { scans: vec![testing::scan(12), testing::scan(13)], current: Some(13) };
        let a = c.access_of(7, &two);
        assert!(a.ok("a") && !a.shown("a"), "opens, but isn't listed: it's another scan");
        assert!(a.ok("b") && a.shown("b"));
        assert_eq!(a.scan, Some(13));
        assert!(!Access::nothing(7).ok("a"), "nothing known, nothing open");
        assert!(Access::default().ok("nada"), "the administrator's password");
    }

    #[test]
    fn every_work_gets_the_first_scan_once_and_a_works_files_stay() {
        let r = root("migrate");
        for w in ["uno", "banco", "_archived/vieja"] {
            std::fs::create_dir_all(r.join(w).join("raw")).unwrap();
            std::fs::write(r.join(w).join("rules.yaml"), "obra: {}\n").unwrap();
        }
        // (one of another scan keeps it)
        std::fs::create_dir_all(r.join("otra").join("raw")).unwrap();
        write_work_scan(&r.join("otra"), 77).unwrap();
        let c = cap(&r);
        assert_eq!((c.scan_of("uno"), c.scan_of("banco"), c.scan_of("vieja"), c.scan_of("otra")), (Some(FIRST_SCAN), Some(FIRST_SCAN), Some(FIRST_SCAN), Some(77)));
        assert_eq!(std::fs::read_to_string(r.join("uno/rules.yaml")).unwrap(), "obra: {}\n", "its files untouched");
        // (once: a work with no scan after that stays with none)
        std::fs::create_dir_all(r.join("nueva").join("raw")).unwrap();
        assert_eq!(cap(&r).scan_of("nueva"), None);
    }

    #[test]
    fn operators_are_a_list_of_capibara_ids() {
        assert_eq!(operators_in("1, 42,abc 7"), [1, 42, 7].into_iter().collect());
        assert!(operators_in("").is_empty());
        let r = root("ops");
        std::fs::write(r.join(".capibara_service"), "CAPIKOMA_OPERATORS=3,9\n").unwrap();
        let c = cap(&r);
        assert!(c.is_operator(9) && !c.is_operator(4));
    }

    #[test]
    fn what_the_app_is_told_never_has_the_session() {
        let r = root("noleak");
        let c = cap(&r);
        link(&c, 7);
        let v = c.view(7, &|w| if w == "scan:12" { -0.42 } else { 9.0 });
        assert_eq!(v["scans"][0]["saldoUsd"], -0.42, "the Capikoma balance of that scan: {v}");
        assert!(v["scans"][0].get("disponibleUsd").is_none(), "the earnings on Capibara are never said");
        let s = v.to_string();
        assert!(!s.contains(SESION) && s.contains("\"gate\":\"in\""), "{s}");
        assert_eq!(c.view(8, &|_| 0.0)["gate"], "unknown");
        // (no puedeGastar: no balance)
        let k = Known { scans: vec![Scan { puede_gastar: false, ..testing::scan(13) }], current: Some(13) };
        assert!(view_of(&k, false, &|_| 5.0, RECARGA_URL)["scans"][0].get("saldoUsd").is_none());
        assert_eq!(v["scans"][0]["recargaUrl"], "https://capibaratraductor.com/scan-12/admin/finance?capikoma=recargar&monto=5", "no setting: the scan's finance page");
        let s = Scan { slug: "mi scan".into(), ..testing::scan(12) };
        assert_eq!(recarga_url("https://c.com/admin/finanzas?scan={slug}&id={id}&enviar=capikoma", &s), "https://c.com/admin/finanzas?scan=mi%20scan&id=12&enviar=capikoma");
    }
}
