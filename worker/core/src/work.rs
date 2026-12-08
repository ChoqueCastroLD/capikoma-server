//! The work: asks the Capikoma server for tasks over HTTPS (nothing on this PC listens: no ports to open), does them
//! with Capishot's command line (`capishot-cli`, built with AI: it uses the GPU through DirectML, DirectX 12 / Vulkan,
//! else the CPU) and sends the result back.
//!
//! On Windows the upscale runs on DirectML (ONNX Runtime): MangaJaNai is several times faster there than on wgpu
//! (34 s against 2 s for a 2x page on an RTX 3060 Ti), IllustrationJaNai V3 (FDAT, colour pages) too (Capishot
//! measured a colour page at 4x in about 6.5 s against 27 s). Capishot loads ONNX Runtime at run time; its DLLs come with
//! the installer, else are fetched once from Microsoft's NuGet packages into the data folder. When DirectML can't
//! run (no DLLs, an old driver) the upscale goes on wgpu as before.

use crate::config::{Device, Scope, Settings};
use crate::models;
use crate::state::{self, Conn};
use crate::{say, warn};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The work, until the settings change (`generation`): then it starts again with the new ones. Never returns: when
/// it can't work with the settings (said), it waits for others. `dir`: the data folder.
pub fn serve(dir: &Path) -> ! {
    let sh = state::get();
    loop {
        let (cfg, generation) = {
            let c = sh.control();
            (c.settings.clone(), c.generation)
        };
        let changed = || sh.control().generation != generation;
        if let Err(e) = serve_with(&cfg, dir, &changed) {
            warn!("{e}");
            sh.update(|s| {
                s.conn = if cfg.problem().is_some() { Conn::Setup(e.clone()) } else { Conn::Stopped(e.clone()) };
                s.error = true;
            });
            while !changed() {
                std::thread::sleep(Duration::from_millis(300));
            }
        }
    }
}

/// The work with one set of settings, until they change (Ok) or it can't go on (Err, said plainly).
fn serve_with(cfg: &Settings, dir: &Path, changed: &dyn Fn() -> bool) -> Result<(), String> {
    let sh = state::get();
    if let Some(p) = cfg.problem() {
        return Err(p);
    }
    let (app, version) = state::app();
    say!("{app} {version}, servidor {}", cfg.server);
    let mut w = Worker::prepare(cfg, dir, "work")?;
    // (once per process: in the app the loop goes on working after it, `capikoma --bench-upscale`)
    static BENCHED: AtomicBool = AtomicBool::new(false);
    if std::env::args().any(|a| a == "--bench-upscale") && !BENCHED.swap(true, Ordering::Relaxed) {
        let report = w.bench_upscale()?;
        say!("{report}");
        let _ = std::fs::write(dir.join("bench-upscale.txt"), &report);
        say!("Guardado en bench-upscale.txt y enviado a Capikoma.");
    }
    let mut idle = 0u32;
    let mut said_waiting = false;
    let mut sender = Sender::default();
    loop {
        if changed() {
            say!("Ajustes nuevos: empiezo otra vez");
            return Ok(());
        }
        // paused, off, the person's own AI running here, or the PC in use with "solo cuando la PC está inactiva": no
        // asking (nothing is taken)
        let (paused, only_idle) = {
            let c = sh.control();
            (c.paused, c.settings.only_idle)
        };
        let in_use = only_idle && crate::sys::idle_secs() < crate::config::IDLE_MINUTES * 60;
        if let Some(wait) = state::gate(paused, cfg.scope, state::own_ai(), state::held(), in_use) {
            sh.set_conn(wait);
            said_waiting = false;
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }
        match w.api.next(cfg.scope, sender.id()) {
            Ok(Some(task)) => {
                idle = 0;
                said_waiting = false;
                let id = task["id"].as_str().unwrap_or_default().to_string();
                // (a server that doesn't know `sending` hands back the one going up: it waits for it, then asks again)
                if sender.id() == Some(id.as_str()) {
                    sender.wait();
                    continue;
                }
                // (it holds the task from here: the server hears of it, however long it takes, off this thread)
                w.gone = Arc::new(AtomicBool::new(false));
                let _beating = Beating::start(w.api.clone(), id.clone(), w.gone.clone());
                // (the person's AI started while asking: it goes first, the task after it)
                while state::own_ai() {
                    sh.set_conn(Conn::Yielding);
                    std::thread::sleep(Duration::from_millis(100));
                }
                let t0 = Instant::now();
                let ran = w.run(&task);
                let cancelled = ran.as_ref().err().is_some_and(|e| e == CANCELLED);
                state::task_ended(&task, t0.elapsed().as_secs_f64(), ran.as_ref().ok().and_then(|d| d.as_deref()).unwrap_or(""), ran.as_ref().err().map(String::as_str), cancelled);
                match ran {
                    // (nobody wants it any more: free at once for the next, and it never counted)
                    Err(_) if cancelled => {
                        say!("  cancelada: la dejo y sigo con la siguiente");
                        let _ = w.api.release(&id, true, "", "");
                    }
                    Ok(device) => {
                        sh.update(|s| s.error = false);
                        match w.to_send.take() {
                            Some(p) => {
                                say!("  escalada en {:.0} s{}", t0.elapsed().as_secs_f64(), device.as_deref().map(|d| format!(" ({d})")).unwrap_or_default());
                                sender.send(w.api.clone(), id.clone(), w.gone.clone(), p, t0);
                            }
                            None => {
                                say!("  listo en {:.0} s{}", t0.elapsed().as_secs_f64(), device.as_deref().map(|d| format!(" ({d})")).unwrap_or_default());
                                let _ = w.api.release(&id, true, "", device.as_deref().unwrap_or(""));
                            }
                        }
                    }
                    Err(e) => {
                        warn!("  falló: {e}");
                        sh.update(|s| s.error = true);
                        let _ = w.api.release(&id, false, &e, "");
                        if e.starts_with(NO_GPU) {
                            return Err(format!("{e}. Sin GPU esta PC no toma trabajo: otra con GPU lo hará"));
                        }
                        // broken Capishot sessions are started again for the next task
                        w.pool.clear();
                        std::thread::sleep(Duration::from_secs(10));
                    }
                }
                // (asking for the next takes up to 25 s: meanwhile it isn't on this one)
                sh.set_conn(Conn::Waiting);
            }
            Ok(None) => {
                if !said_waiting {
                    say!("Conectado. Esperando trabajo…");
                    said_waiting = true;
                }
                sh.update(|s| {
                    if matches!(s.conn, Conn::Offline { .. }) {
                        s.error = false;
                    }
                    s.conn = Conn::Waiting;
                });
                // the ask itself waited; a short pause only so an old server (that answers at once) is not hammered
                idle = idle.saturating_add(1);
                std::thread::sleep(Duration::from_millis(if idle > 1 { 500 } else { 0 }));
            }
            Err(e) => {
                warn!("Sin conexión con Capikoma: {e}. Reintento en 30 s.");
                said_waiting = false;
                let retry_at = Instant::now() + Duration::from_secs(30);
                sh.update(|s| {
                    s.conn = Conn::Offline { error: e.clone(), retry_at };
                    s.error = true;
                });
                while Instant::now() < retry_at && !changed() {
                    std::thread::sleep(Duration::from_millis(300));
                }
            }
        }
    }
}

/// Capishot's command line: the path in the settings, else the one installed beside the app, else on the PATH.
fn capishot_path(cfg: &Settings) -> PathBuf {
    if !cfg.capishot.is_empty() {
        return PathBuf::from(&cfg.capishot);
    }
    let name = if cfg!(windows) { "capishot-cli.exe" } else { "capishot-cli" };
    let next_to = crate::config::program_dir().join(name);
    if next_to.exists() { next_to } else { PathBuf::from(name) }
}

// ---- Capikoma's API

#[derive(Clone)]
pub struct Api {
    agent: ureq::Agent,
    /// For the beats: a server that doesn't answer doesn't hold them.
    quick: ureq::Agent,
    base: String,
    auth: String,
    /// What it says it can do (`api/gpu/next?caps=`): `upfit` (a resample, Capishot's `image.imageSize`) only with the
    /// Capishot installed with the app; one of the person's own may be older and answer «unknown method».
    caps: &'static str,
}

impl Api {
    pub fn new(cfg: &Settings) -> Api {
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(300)).timeout_write(Duration::from_secs(300)).build();
        let quick = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5)).timeout_read(Duration::from_secs(10)).timeout_write(Duration::from_secs(10)).build();
        let caps = if cfg.capishot.is_empty() { "upopts,upfit" } else { "upopts" };
        Api { agent, quick, base: format!("{}/", cfg.server), auth: format!("Bearer {}", cfg.token), caps }
    }

    fn url(&self, rel: &str) -> String {
        format!("{}{}", self.base, rel.trim_start_matches('/'))
    }

    fn next(&self, scope: Scope, sending: Option<&str>) -> Result<Option<Value>, String> {
        // Capikoma holds the ask open up to 25 s while there is nothing: work starts as soon as it appears (`v`: this
        // app's version, so the team sees whose is old; `scope`: «Toma trabajo de», whose pages it takes)
        let mut url = format!("api/gpu/next?wait=25&caps={}&v={}&scope={}", self.caps, state::app().1, scope.key());
        if let Some(id) = sending {
            url.push_str(&format!("&sending={id}"));
        }
        let r = self.agent.get(&self.url(&url)).set("Authorization", &self.auth).call().map_err(why)?;
        if r.status() == 204 {
            return Ok(None);
        }
        r.into_json().map(Some).map_err(|e| e.to_string())
    }

    /// Whether the server takes this token, asking for no kind of task (nothing is taken).
    pub fn check(&self) -> Result<(), String> {
        let r = self.agent.get(&self.url(&format!("api/gpu/next?wait=0&kinds=none&v={}", state::app().1))).set("Authorization", &self.auth).call().map_err(why)?;
        let _ = r;
        Ok(())
    }

    fn get_bytes(&self, rel: &str) -> Result<Vec<u8>, String> {
        let r = self.agent.get(&self.url(rel)).set("Authorization", &self.auth).call().map_err(why)?;
        let mut b = vec![];
        r.into_reader().take(500 << 20).read_to_end(&mut b).map_err(|e| e.to_string())?;
        Ok(b)
    }

    fn post_json(&self, rel: &str, v: &Value) -> Result<Value, String> {
        let r = self.agent.post(&self.url(rel)).set("Authorization", &self.auth).send_json(v.clone()).map_err(why)?;
        r.into_json().map_err(|e| e.to_string())
    }

    fn post_png(&self, rel: &str, png: &[u8]) -> Result<Value, String> {
        let r = self.agent.post(&self.url(rel)).set("Authorization", &self.auth).set("Content-Type", "image/png").send_bytes(png).map_err(why)?;
        r.into_json().map_err(|e| e.to_string())
    }

    /// The PNG sent in parts of at most `part_max` (0: in one), each its own request tried again when cut: a request
    /// past Cloudflare's 100 s is cut whatever happens, and a 31 MB page at 300 KB/s is one. `sent`: how many bytes
    /// went in all (false stops it: [`CANCELLED`]).
    fn post_png_parts(&self, rel: &str, png: &[u8], part_max: usize, sent: &mut dyn FnMut(usize) -> bool) -> Result<Value, String> {
        if part_max == 0 || png.len() <= part_max {
            return self.post_png_counted(rel, png, sent);
        }
        let parts: Vec<&[u8]> = png.chunks(part_max).collect();
        let n = parts.len();
        let mut before = 0;
        let mut last = Value::Null;
        for (i, part) in parts.into_iter().enumerate() {
            let sep = if rel.contains('?') { '&' } else { '?' };
            last = self.post_png_counted(&format!("{rel}{sep}part={i}&parts={n}"), part, &mut |at| sent(before + at))?;
            before += part.len();
        }
        Ok(last)
    }

    /// The PNG sent, `sent` told how many bytes went (false stops it: [`CANCELLED`]).
    fn post_png_counted(&self, rel: &str, png: &[u8], sent: &mut dyn FnMut(usize) -> bool) -> Result<Value, String> {
        struct Counted<'a, 'b> {
            png: &'a [u8],
            at: usize,
            sent: &'b mut dyn FnMut(usize) -> bool,
        }
        impl Read for Counted<'_, '_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !(self.sent)(self.at) {
                    return Err(std::io::Error::other(CANCELLED));
                }
                let n = buf.len().min(self.png.len() - self.at).min(256 << 10);
                buf[..n].copy_from_slice(&self.png[self.at..self.at + n]);
                self.at += n;
                Ok(n)
            }
        }
        // (a connection the pool kept through a long upscale may be dead by now, closed by the server or Cloudflare: the
        // first write fails at once, "forcibly closed by the remote host". It goes again on a new one, never on an HTTP
        // answer: Fire Punch c006 p156 and p157 lost 8 and 27 min of upscale that way)
        let mut tries = 0;
        loop {
            tries += 1;
            let r = self.agent.post(&self.url(rel)).set("Authorization", &self.auth).set("Content-Type", "image/png").set("Content-Length", &png.len().to_string()).send(Counted { png, at: 0, sent: &mut *sent });
            match r {
                Err(ureq::Error::Transport(t)) if tries < UPLOAD_TRIES && !t.to_string().contains(CANCELLED) => {
                    warn!("  la subida se cortó ({t}), otra vez");
                    // (a deploy of the server takes about a minute to answer again: waited for, the page isn't upscaled twice)
                    std::thread::sleep(Duration::from_secs((5 * tries as u64).min(30)));
                }
                // (the proxy's answer while the server restarts: the same wait)
                Err(ureq::Error::Status(code, _)) if tries < UPLOAD_TRIES && matches!(code, 502..=504) => {
                    warn!("  el servidor se está reiniciando (HTTP {code}), espero y sigo");
                    std::thread::sleep(Duration::from_secs((5 * tries as u64).min(30)));
                }
                r => return r.map_err(why)?.into_json().map_err(|e| e.to_string()),
            }
        }
    }

    /// A beat: on what it is and how far. -> whether the task is gone. An old server, or none, says nothing: it goes on.
    fn beat(&self, body: &Value) -> bool {
        let Ok(r) = self.quick.post(&self.url("api/gpu/beat")).set("Authorization", &self.auth).send_json(body.clone()) else { return false };
        r.into_json::<Value>().is_ok_and(|v| v["gone"] == true)
    }

    fn release(&self, id: &str, done: bool, error: &str, device: &str) -> Result<(), String> {
        self.agent
            .post(&self.url("api/gpu/release"))
            .set("Authorization", &self.auth)
            .send_json(json!({"id": id, "done": done, "error": error, "device": device}))
            .map_err(why)?;
        Ok(())
    }
}

/// How many times an upload goes before it fails: a cut connection, not an answer of the server, is tried again.
const UPLOAD_TRIES: u32 = 8;

/// An HTTP error with the server's own message.
fn why(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, r) => {
            let body = r.into_string().unwrap_or_default();
            let msg = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"].as_str().map(str::to_string)).unwrap_or(body);
            match code {
                401 => "token inválido o revocado: vuelve a entrar en Capikoma".to_string(),
                _ => format!("HTTP {code}: {msg}"),
            }
        }
        other => other.to_string(),
    }
}

// ---- the beat: what the server hears while a task runs

/// A beat at least this often while it works.
const BEAT_EVERY: Duration = Duration::from_secs(15);
/// Sooner when the numbers moved, so whoever watches sees the bar go (and Cancelar arrives within a few tiles).
const BEAT_MOVED: Duration = Duration::from_secs(2);

/// The beat's body for what the work says now; None when it isn't on a task.
fn beat_body(id: &str, conn: &Conn) -> Option<Value> {
    match conn {
        Conn::Working { stage, done, total, device, .. } => Some(json!({"id": id, "stage": stage, "done": done, "total": total, "device": device})),
        Conn::Yielding => Some(json!({"id": id, "stage": "wait"})),
        // (the models arriving in the middle of the task: the percent in its line)
        Conn::Starting(what) => Some(json!({"id": id, "stage": "models", "done": percent_in(what), "total": 100})),
        _ => None,
    }
}

/// The percent of "Descargando los modelos de IA, 42 % de 600 MB".
fn percent_in(what: &str) -> u64 {
    what.split(" % ").next().and_then(|a| a.rsplit(' ').next()).and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// Whether to beat now: the first at once, a new stage at once, moved numbers every [`BEAT_MOVED`], else every
/// [`BEAT_EVERY`].
fn beat_due(last: Option<(&Value, Duration)>, now: &Value) -> bool {
    let Some((body, ago)) = last else { return true };
    body["stage"] != now["stage"] || (body != now && ago >= BEAT_MOVED) || ago >= BEAT_EVERY
}

/// An upscaled page waiting to go up.
struct ToSend {
    png: Vec<u8>,
    upload: String,
    /// The largest part the server takes in one request (its task's `upload_parts`); 0: all of it in one.
    part_max: usize,
    secs: f64,
    ran: String,
    said: String,
}

/// The one result going up beside the work: its task, and the thread sending it. Dropped, it waits for it.
#[derive(Default)]
struct Sender {
    on: Option<(String, std::thread::JoinHandle<()>)>,
}

impl Sender {
    /// The task being sent, for `api/gpu/next` (`sending`).
    fn id(&self) -> Option<&str> {
        self.on.as_ref().filter(|(_, h)| !h.is_finished()).map(|(id, _)| id.as_str())
    }

    /// Waits for the one going up, if any.
    fn wait(&mut self) {
        if let Some((_, h)) = self.on.take() {
            let _ = h.join();
        }
    }

    /// `p` sent for task `id` on its own thread (after the one before), its task held by its beats until it arrived, then
    /// given back: done, cancelled (gone meanwhile) or failed.
    fn send(&mut self, api: Api, id: String, gone: Arc<AtomicBool>, p: ToSend, started: Instant) {
        self.wait();
        let tid = id.clone();
        let h = std::thread::Builder::new().name("gpu-send".into()).spawn(move || {
            let total = p.png.len();
            let sent_mb = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let _beating = Beating::sending(api.clone(), id.clone(), gone.clone(), sent_mb.clone(), (total >> 20).max(1) as u64);
            say!("  enviando {} MB (la siguiente página ya puede empezar)", total >> 20);
            let r = api.post_png_parts(&p.upload, &p.png, p.part_max, &mut |at| {
                sent_mb.store((at >> 20) as u64, Ordering::Relaxed);
                !gone.load(Ordering::Relaxed)
            });
            let sh = state::get();
            match r {
                // (410: it went while this was on its way; only what arrived counts in Hoy)
                Err(e) if e.starts_with("HTTP 410") || e.contains(CANCELLED) => {
                    say!("  {}: cancelada mientras se enviaba", id);
                    let _ = api.release(&id, true, "", "");
                }
                Err(e) => {
                    warn!("  falló al enviar: {e}");
                    sh.update(|s| s.error = true);
                    let _ = api.release(&id, false, &e, "");
                }
                Ok(_) => {
                    sh.update(|s| s.last_upscale = Some((p.secs, p.ran.clone())));
                    sh.count(0, 1, p.secs);
                    say!("  enviada en {:.0} s desde que empezó ({})", started.elapsed().as_secs_f64(), p.said);
                    let _ = api.release(&id, true, "", &p.said);
                }
            }
        });
        if let Ok(h) = h {
            self.on = Some((tid, h));
        }
    }
}

impl Drop for Sender {
    fn drop(&mut self) {
        self.wait();
    }
}

/// While it lives the server hears of the task, from its own thread (the GPU's is busy for minutes at a time), and `gone`
/// says when the task isn't this worker's any more. It never holds up the work: dropped, its thread leaves by itself.
struct Beating(Arc<AtomicBool>);

impl Beating {
    fn start(api: Api, id: String, gone: Arc<AtomicBool>) -> Beating {
        Beating::with(api, gone, move || beat_body(&id, &state::get().status().conn.clone()))
    }

    /// A task whose result goes up on its own thread while the next one runs: its beats say how far the sending is.
    fn sending(api: Api, id: String, gone: Arc<AtomicBool>, sent: Arc<std::sync::atomic::AtomicU64>, total_mb: u64) -> Beating {
        Beating::with(api, gone, move || Some(json!({"id": id, "stage": "send", "done": sent.load(Ordering::Relaxed), "total": total_mb})))
    }

    fn with(api: Api, gone: Arc<AtomicBool>, body_of: impl Fn() -> Option<Value> + Send + 'static) -> Beating {
        let stop = Arc::new(AtomicBool::new(false));
        let quit = stop.clone();
        let _ = std::thread::Builder::new().name("gpu-beat".into()).spawn(move || {
            let mut last: Option<(Value, Instant)> = None;
            while !quit.load(Ordering::Relaxed) {
                if let Some(body) = body_of() {
                    if beat_due(last.as_ref().map(|(b, t)| (b, t.elapsed())), &body) {
                        if api.beat(&body) {
                            gone.store(true, Ordering::Relaxed);
                        }
                        last = Some((body, Instant::now()));
                    }
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Beating(stop)
    }
}

impl Drop for Beating {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

// ---- one Capishot session (capishot-cli serve: JSON lines on stdio), kept between tasks so the models stay loaded

struct Capi {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Capi {
    fn start(cli: &Path, root: &Path, lama: Option<&Path>, onnx: Option<&Path>) -> Result<Capi, String> {
        let root = root.to_string_lossy().to_string();
        let mut cmd = Command::new(cli);
        if let Some(l) = lama {
            cmd.env("CAPISHOT_LAMA_WEIGHTS", l);
        }
        // Capishot looks for onnxruntime.dll next to itself or here (DirectML.dll beside it); the DLLs live outside
        // capishot/<size>/ so a new Capishot doesn't fetch them again
        if let Some(o) = onnx {
            cmd.env("PHOTOCRAFT_AI_ONNXRUNTIME", o);
        }
        // the upscales' weights from the app's one models folder (searched before Capishot's own)
        cmd.env("PHOTOCRAFT_AI_MODELS", &models::store().dir);
        // a console program started from a window program: without this Windows opens a console for it
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd
            .args(["serve", "--automation-read-root", &root, "--automation-write-root", &root])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("no pude abrir {} ({e}): reinstala Capikoma o pon la ruta de capishot-cli en capikoma.json", cli.display()))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Ok(Capi { child, stdin, stdout, next_id: 0 })
    }

    fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        self.call_with(method, params, None)
    }

    /// A call that, with `progress`, asks Capishot for its job's progress lines (`"progress": true`: one per change,
    /// before the reply; a Capishot without them just answers) and hands each to it. When it says false the session
    /// is closed (the only way to stop a job while its reply is awaited) and the call fails with [`STOPPED`].
    fn call_with(&mut self, method: &str, params: Value, mut progress: Option<&mut dyn FnMut(f64, &str) -> bool>) -> Result<Value, String> {
        self.next_id += 1;
        let id = self.next_id;
        let mut req = json!({"id": id, "method": method, "params": params});
        if progress.is_some() {
            req["progress"] = json!(true);
        }
        writeln!(self.stdin, "{req}").map_err(|e| format!("Capishot se cerró: {e}"))?;
        self.stdin.flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        loop {
            line.clear();
            if self.stdout.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                return Err(format!("Capishot se cerró durante {method}"));
            }
            let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
            if msg["id"].as_u64() != Some(id) {
                continue;
            }
            // a progress line is never the reply
            if msg["event"].is_string() {
                if let Some(f) = progress.as_mut() {
                    if !f(msg["progress"].as_f64().unwrap_or(0.0), msg["message"].as_str().unwrap_or("")) {
                        let _ = self.child.kill();
                        return Err(STOPPED.into());
                    }
                }
                continue;
            }
            if !msg["error"].is_null() {
                let e = &msg["error"];
                let text = e.as_str().map(str::to_string).or_else(|| e["message"].as_str().map(str::to_string)).unwrap_or_else(|| e.to_string());
                return Err(format!("{method}: {text}"));
            }
            return Ok(msg["result"].clone());
        }
    }

    fn run(&mut self, command: &str, params: Value) -> Result<Value, String> {
        self.call("engine.execute", json!({"command": command, "params": params, "wait": true}))
    }

    fn run_with_progress(&mut self, command: &str, params: Value, f: &mut dyn FnMut(f64, &str) -> bool) -> Result<Value, String> {
        self.call_with("engine.execute", json!({"command": command, "params": params, "wait": true}), Some(f))
    }

    /// Every open document closed (the session keeps only the models between tasks).
    fn close_all(&mut self) {
        for _ in 0..8 {
            let n = self.call("session.list", json!({})).ok().map(|s| s.get("documents").cloned().unwrap_or(s)).and_then(|d| d.as_array().map(Vec::len)).unwrap_or(0);
            if n == 0 || self.call("doc.close", json!({"index": n - 1})).is_err() {
                break;
            }
        }
    }
}

impl Drop for Capi {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

// ---- the work

struct Worker {
    api: Api,
    cli: PathBuf,
    work: PathBuf,
    /// Capishot sessions (each with the model loaded): the first for everything, the others run fragments beside it so
    /// the GPU computes one while another opens or saves.
    pool: Vec<Capi>,
    parallel: usize,
    /// Manga LaMa's weights in the shared models folder, handed to Capishot.
    lama: PathBuf,
    /// The folder with ONNX Runtime's DLLs, handed to every Capishot session (DirectML).
    onnx: Option<PathBuf>,
    /// Whether the upscale tries DirectML first; why not, when it doesn't (no DLLs, it failed once: wgpu from then on).
    directml: Result<(), String>,
    /// Where the image AI runs, as the person chose it.
    device: Device,
    /// An upscale's result to send, handed to the serve loop's sender when the task ends.
    to_send: Option<ToSend>,
    /// The server said the task under way isn't this worker's any more.
    gone: Arc<AtomicBool>,
}

pub const NO_GPU: &str = "no se encontró una GPU utilizable: actualiza el driver de la tarjeta (DirectX 12 o Vulkan). El programa no trabaja en la CPU porque sería muy lento";

/// A job the worker stopped (by closing its Capishot session).
const STOPPED: &str = "detenido por el programa";
/// The task was cancelled, or another took its place: nothing failed.
const CANCELLED: &str = "cancelada";
/// Capishot's progress message when a GPU run moves to the CPU (`photocraft_engine::ai_cmds::SWITCHING_TO_CPU`).
const SWITCHING_TO_CPU: &str = "Switching to the CPU";

/// Which runtime an upscale ran on, as Capishot's progress lines say: "Upscaling with … (GPU, DirectML) (tile 3 of
/// 12)"; wgpu says "(GPU, DiscreteGpu(0))", the processor "(CPU)". A Capishot without progress lines: `Unknown`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ran {
    DirectMl,
    Wgpu,
    Cpu,
    Unknown,
}

impl Ran {
    fn from_message(m: &str) -> Option<Ran> {
        if m.starts_with(SWITCHING_TO_CPU) || m.contains("(CPU)") {
            Some(Ran::Cpu)
        } else if m.contains("(GPU, DirectML)") {
            Some(Ran::DirectMl)
        } else if m.contains("(GPU") {
            Some(Ran::Wgpu)
        } else {
            None
        }
    }

    fn label(self) -> &'static str {
        match self {
            Ran::DirectMl => "DirectML",
            Ran::Wgpu => "wgpu",
            Ran::Cpu => "CPU",
            Ran::Unknown => "GPU",
        }
    }
}

/// `(3, 12)` from Capishot's "… (tile 3 of 12)".
fn tile_in(m: &str) -> Option<(u64, u64)> {
    let open = m.rfind("(tile ")?;
    let (a, b) = m[open + 6..].strip_suffix(')')?.split_once(" of ")?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// What an upscale under way does now, for its line and for the server.
fn set_stage(stage: &'static str, words: &str, n: usize, of: u64) {
    state::get().update(|s| {
        if let Conn::Working { stage: st, detail, done, total, .. } = &mut s.conn {
            (*st, *detail, *done, *total) = (stage, words.to_string(), n, of as usize);
        }
    });
}

/// The name a run goes by: the GPU's, when the last reply named it on this same runtime, else the runtime.
fn device_name(ran: Ran, known: &str) -> String {
    if known.contains(ran.label()) { known.to_string() } else { ran.label().to_string() }
}

/// One upscale done: Capishot's reply, where it ran and how long the upscale itself took (opening the page apart).
struct Upscaled {
    res: Value,
    ran: Ran,
    secs: f64,
}

/// One fragment redrawn, with the time of each step.
struct Redrawn {
    name: String,
    png: Vec<u8>,
    x: u32,
    y: u32,
    /// Where Manga LaMa ran ([`lama_label`]'s tags).
    device: &'static str,
    /// Capishot's Remove changed no pixel: `png` is empty and the server is told so, no second run.
    nothing: bool,
    /// The runtime, as Capishot's reply names it ("NVIDIA GeForce RTX 3060 Ti (DirectML)").
    runtime: String,
    t_open: f64,
    t_select: f64,
    t_lama: f64,
    t_save: f64,
}

/// One fragment in a Capishot session working in `dir`, as the browser does it (web/lama-remove.js): its crop opened
/// (PNG: what changed is found by comparing pixels), exactly its mask selected, Capishot's Remove tool with Manga LaMa on
/// it, then on each of its follow-up masks (`then`), and only the pixels that changed sent, with their place on the
/// page. None when it has nothing to redraw. `device`: where Manga LaMa is asked to run ([`Worker::lama_on`]).
impl Redrawn {
    /// Where Manga LaMa ran, as the reply said, into the status (Este equipo, the tray, the window).
    fn ran_on(&self, s: &mut state::Status) {
        s.device = if self.runtime.is_empty() { lama_label(self.device).into() } else { self.runtime.clone() };
        s.lama = self.device;
    }

    /// Where it ran, for the log: "GPU (DirectML): NVIDIA GeForce RTX 3060 Ti (DirectML)", the reply's name after ours.
    fn said(&self) -> String {
        if self.runtime.is_empty() { lama_label(self.device).into() } else { format!("{}: {}", lama_label(self.device), self.runtime) }
    }
}

fn redraw_one(c: &mut Capi, dir: &Path, it: &Value, bytes: Result<Vec<u8>, String>, device: &'static str) -> Result<Option<Redrawn>, String> {
    let name = it["name"].as_str().unwrap_or_default().to_string();
    let crop: Vec<u32> = it["crop"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default();
    if crop.len() != 4 {
        return Err(format!("{name}: sin recorte"));
    }
    let bytes = bytes?;
    if !bytes.starts_with(b"\x89PNG") {
        return Err(format!("{name}: el recorte no es PNG"));
    }
    let Some(remove) = remove_params(&it["polys"]) else { return Ok(None) };
    let src = dir.join("fragment.png");
    let out = dir.join("fragment-out.png");
    let t = Instant::now();
    std::fs::write(&src, &bytes).map_err(|e| e.to_string())?;
    c.close_all();
    c.call("doc.open", json!({"path": src.to_string_lossy()}))?;
    let info = c.call("doc.inspect", json!({}))?;
    let bg = info["layers"].as_array().and_then(|l| l.last()).and_then(|l| l["id"].as_u64()).ok_or("el recorte no tiene capas")?;
    let t_open = t.elapsed().as_secs_f64();
    let t = Instant::now();
    c.run("layer.select", json!({"layer": bg}))?;
    for p in mask_selection(&it["polys"], &it["holes"]) {
        c.run("select.lasso", p)?;
    }
    let t_select = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut remove = remove;
    remove["layer"] = json!(bg);
    let (res, mut cpu) = remove_lama(c, remove, device)?;
    let mut filled = said_changed(&res);
    c.run("select.deselect", json!({}))?;
    // what Capishot says it touched ([x, y, w, h]), else the whole crop
    let mut region = touched(&res);
    // the follow-up masks (a big mask's bands over line art), redrawn again in the same document at full resolution
    for t_ in it["then"].as_array().into_iter().flatten() {
        let Some(mut p) = remove_params(&t_["polys"]) else { continue };
        for s in mask_selection(&t_["polys"], &t_["holes"]) {
            c.run("select.lasso", s)?;
        }
        p["layer"] = json!(bg);
        let (r, on_cpu) = remove_lama(c, p, device)?;
        cpu |= on_cpu;
        filled |= said_changed(&r);
        c.run("select.deselect", json!({}))?;
        region = union_box(region, touched(&r));
    }
    let t_lama = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let device = if cpu { "cpu" } else { device };
    let runtime = res["device"].as_str().unwrap_or_default().to_string();
    let (png, rx, ry, nothing) = if filled {
        c.call("doc.save", json!({"path": out.to_string_lossy()}))?;
        let after = std::fs::read(&out).map_err(|e| e.to_string())?;
        let (png, rx, ry) = changed_png(&bytes, &after, region.unwrap_or((0, 0, u32::MAX, u32::MAX)))?;
        if rgba(&png)?.2.chunks_exact(4).all(|p| p[3] == 0) { (vec![], 0, 0, true) } else { (png, rx, ry, false) }
    } else {
        (vec![], 0, 0, true)
    };
    c.close_all();
    if nothing {
        say!("  {name}: Manga LaMa no cambió ningún píxel. Capishot dijo: {res}");
    }
    let t_save = t.elapsed().as_secs_f64();
    Ok(Some(Redrawn { name, png, x: crop[0] + rx, y: crop[1] + ry, device, nothing, runtime, t_open, t_select, t_lama, t_save }))
}

/// Whether Capishot's Remove says it filled something: `{"changed": false}` is its way of saying nothing.
fn said_changed(res: &Value) -> bool {
    res["changed"].as_bool() != Some(false)
}

/// The Remove tool with Manga LaMa on `device`; -> its reply and whether it ran on the processor, as the reply says
/// (`cpu`: it ended there, a software GPU or a GPU failure mid-run that the CPU finished, `fellBack`). A run Capishot
/// can't move (the GPU failed after a CPU run in the same session) fails, and runs again here on the processor:
/// slower, the same fill.
fn remove_lama(c: &mut Capi, mut params: Value, device: &str) -> Result<(Value, bool), String> {
    params["device"] = json!(device);
    match c.run("paint.remove", params.clone()) {
        Ok(v) => {
            if v["fellBack"].as_bool() == Some(true) {
                say!("  ojo: la GPU falló a mitad y Capishot terminó Manga LaMa en la CPU");
            }
            let cpu = device == "cpu" || v["cpu"].as_bool() == Some(true);
            Ok((v, cpu))
        }
        Err(e) if device != "cpu" && e != STOPPED && !e.starts_with("Capishot se cerró") => {
            say!("  Manga LaMa en {} falló ({e}): lo hago en la CPU", lama_label(device));
            params["device"] = json!("cpu");
            Ok((c.run("paint.remove", params)?, true))
        }
        Err(e) => Err(e),
    }
}

/// Where Manga LaMa runs, as the worker asks Capishot (`device`) and tells the server (`directml`, `wgpu`, `cpu`),
/// said plainly (the console and the GPU view).
fn lama_label(device: &str) -> &'static str {
    match device {
        "directml" => "GPU (DirectML)",
        "wgpu" => "GPU (wgpu)",
        _ => "CPU",
    }
}

/// Where a task's fragments ran, for the GPU view: "Manga LaMa en GPU (DirectML)", or with the processor's share
/// when some went there ("Manga LaMa en CPU (2 de 5 fragmentos)").
fn lama_summary(devices: &[&str]) -> Option<String> {
    let cpu = devices.iter().filter(|d| **d == "cpu").count();
    match (cpu, devices.first()) {
        (_, None) => None,
        (0, Some(d)) => Some(format!("Manga LaMa en {}", lama_label(d))),
        (n, _) if n == devices.len() => Some("Manga LaMa en CPU".into()),
        (n, _) => Some(format!("Manga LaMa en CPU ({n} de {} fragmentos)", devices.len())),
    }
}

/// What a run of the Remove tool says it touched ([x, y, w, h], `region` or `damage`), None when it says nothing.
fn touched(res: &Value) -> Option<(u32, u32, u32, u32)> {
    let r: Vec<u32> = res["region"].as_array().or(res["damage"].as_array()).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0).max(0.0).round() as u32).collect()).unwrap_or_default();
    (r.len() == 4 && r[2] > 0 && r[3] > 0).then(|| (r[0], r[1], r[2], r[3]))
}

/// The box around two (the browser's unionBox); either may be missing.
fn union_box(a: Option<(u32, u32, u32, u32)>, b: Option<(u32, u32, u32, u32)>) -> Option<(u32, u32, u32, u32)> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let (x, y) = (a.0.min(b.0), a.1.min(b.1));
            Some((x, y, (a.0 + a.2).max(b.0 + b.2) - x, (a.1 + a.3).max(b.1 + b.3) - y))
        }
        (a, b) => a.or(b),
    }
}

/// The Remove tool as the owner set it (web/lama-remove.js REMOVE_SETTINGS): Manga LaMa at its best (its device set
/// by [`remove_lama`]), the model downloaded once and kept loaded; the fill goes into the layer itself, from that
/// layer alone.
fn remove_settings() -> Value {
    json!({
        "ai": true, "model": "manga-lama", "quality": "best", "allowDownload": true, "keepLoaded": true,
        "sampleAllLayers": false, "newLayer": false, "closeLoops": true,
    })
}

/// Width of the strokes along the outline (px), as the browser's (OUTLINE_STROKE).
const OUTLINE_STROKE: u32 = 4;

/// One outline (`[[x, y], …]` or flat `[x, y, …]`) as a closed stroke: the first point again at the end. None under
/// two points.
fn closed_stroke(pl: &Value) -> Option<Vec<[f64; 2]>> {
    let a = pl.as_array()?;
    let mut pts: Vec<[f64; 2]> = if a.first().is_some_and(Value::is_array) {
        a.iter().filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).collect()
    } else {
        a.chunks_exact(2).filter_map(|c| Some([c[0].as_f64()?, c[1].as_f64()?])).collect()
    };
    if pts.len() < 2 {
        return None;
    }
    if pts[0] != pts[pts.len() - 1] {
        pts.push(pts[0]);
    }
    Some(pts)
}

/// paint.remove's params for a mask (the browser's removeParams): each outer outline one closed stroke, all removed
/// together in one run; closeLoops makes what a stroke encloses part of the hole. None without an outline.
fn remove_params(polys: &Value) -> Option<Value> {
    let strokes: Vec<Value> = polys
        .as_array()?
        .iter()
        .filter_map(closed_stroke)
        .map(|points| json!({"points": points, "size": OUTLINE_STROKE, "hardness": 100, "spacing": 5}))
        .collect();
    if strokes.is_empty() {
        return None;
    }
    let mut p = remove_settings();
    p["strokes"] = json!(strokes);
    Some(p)
}

/// The selection made before the Remove tool (the browser's maskSelection): exactly the mask, its outlines added and
/// its holes taken out, so the tool's reach past the outline changes nothing. -> select.lasso params, in order.
fn mask_selection(polys: &Value, holes: &Value) -> Vec<Value> {
    let ok = |v: &Value| -> Vec<Vec<[f64; 2]>> { v.as_array().into_iter().flatten().filter_map(closed_stroke).filter(|p| p.len() >= 4).collect() };
    let mut out: Vec<Value> = ok(polys).into_iter().enumerate().map(|(i, points)| json!({"points": points, "mode": if i == 0 { "replace" } else { "add" }, "antiAlias": true})).collect();
    if !out.is_empty() {
        out.extend(ok(holes).into_iter().map(|points| json!({"points": points, "mode": "subtract", "antiAlias": true})));
    }
    out
}

/// The model asked of Capishot for a page: colour pages on IllustrationJaNai V3 detail (Capishot's `auto` picks V1 for
/// them), grayscale ones on Capishot's `auto` (MangaJaNai by height); the lite model (`fast`, with quality fast) and a
/// model named in Capikoma as they are. `colour` looks at the page, only when `content` doesn't say.
fn upscale_model<'a>(model: &'a str, content: &str, scale: u64, colour: impl FnOnce() -> Result<bool, String>) -> Result<&'a str, String> {
    Ok(match (model, content) {
        ("fast", _) | ("auto", "grayscale") => "auto",
        ("auto", "color") => models::colour_upscale(scale),
        ("auto", _) if colour()? => models::colour_upscale(scale),
        (m, _) => m,
    })
}

/// The tile on wgpu for `model`. ESRGAN: big tiles, fewer passes (what --bench-upscale found fastest there). FDAT
/// (IllustrationJaNai V3): Capishot's own tiles, 192 at 4x and 256 at 2x, measured for it; it takes about 1.7 KB of
/// video memory per output pixel, so MangaJaNai's 1024 would ask for 7 GB.
fn wgpu_tile(model: &str, scale: u64) -> Option<u32> {
    if model.starts_with("illustrationjanai-v3") {
        None
    } else {
        Some(if scale >= 4 { 512 } else { 1024 })
    }
}

/// `[w, h]` from a task's field.
fn size_of(v: &Value) -> Option<[u32; 2]> {
    let a = v.as_array()?;
    Some([u32::try_from(a.first()?.as_u64()?).ok()?, u32::try_from(a.get(1)?.as_u64()?).ok()?]).filter(|s| s[0] > 0 && s[1] > 0)
}

/// RGBA pixels reduced by area averaging: each new pixel the mean of what it covers, parts of a pixel counted as parts.
/// Measured on Superman's pages (blocks of 3.28 px; IllustrationJaNai V3 detail 4x after it): the blocks' peak in the
/// result 2.6 to 7.8 against 24 to 69 without reducing; Lanczos leaves 3.2 to 9.6 and jagged letters, a small blur only softens.
pub fn area_reduce(px: &[u8], w: u32, h: u32, nw: u32, nh: u32) -> Vec<u8> {
    // (each new px's source spans, with their weights)
    let spans = |from: u32, to: u32| -> Vec<Vec<(usize, f32)>> {
        let k = f64::from(from) / f64::from(to);
        (0..to)
            .map(|i| {
                let (a, b) = (f64::from(i) * k, f64::from(i + 1) * k);
                let (first, last) = (a.floor() as u32, (b.ceil() as u32).min(from));
                (first..last).map(|s| (s as usize, ((b.min(f64::from(s + 1)) - a.max(f64::from(s))) / k) as f32)).filter(|x| x.1 > 0.0).collect()
            })
            .collect()
    };
    let (xs, ys) = (spans(w, nw), spans(h, nh));
    // (across first: a row of the page, 4 floats a px, once for all the new rows that use it)
    let row = |y: usize| -> Vec<f32> {
        let src = &px[y * w as usize * 4..(y + 1) * w as usize * 4];
        let mut out = vec![0f32; nw as usize * 4];
        for (o, span) in out.chunks_exact_mut(4).zip(&xs) {
            for (s, weight) in span {
                for c in 0..4 {
                    o[c] += f32::from(src[s * 4 + c]) * weight;
                }
            }
        }
        out
    };
    let mut out = Vec::with_capacity(nw as usize * nh as usize * 4);
    let mut kept: Option<(usize, Vec<f32>)> = None;
    for span in &ys {
        let mut sum = vec![0f32; nw as usize * 4];
        for (y, weight) in span {
            let r = match kept.take() {
                Some((at, r)) if at == *y => r,
                _ => row(*y),
            };
            for (a, b) in sum.iter_mut().zip(&r) {
                *a += b * weight;
            }
            kept = Some((*y, r));
        }
        out.extend(sum.iter().map(|v| (v + 0.5).clamp(0.0, 255.0) as u8));
    }
    out
}

/// MangaJaNai's grayscale test as Capishot's `image.upscaleAi` runs it (`photocraft_ai::mangajanai::is_grayscale`,
/// threshold 12, on the page over white; a Grayscale document always is): pure black and white pixels left out, the
/// channels' differences past the threshold averaged, at most 1 is grayscale; a page of only black and white is not.
pub fn grayscale_png(png_bytes: &[u8]) -> Result<bool, String> {
    const THRESHOLD: i32 = 12;
    let mut dec = png::Decoder::new(png_bytes);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut rd = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; rd.output_buffer_size()];
    let info = rd.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let ch = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        _ => return Ok(true),
    };
    let over_white = |v: u8, a: u8| ((u32::from(v) * u32::from(a) + 255 * (255 - u32::from(a)) + 127) / 255) as i32;
    let (mut sum, mut count) = (0u64, 0u64);
    for row in 0..info.height as usize {
        for p in buf[row * info.line_size..][..info.width as usize * ch].chunks_exact(ch) {
            let a = if ch == 4 { p[3] } else { 255 };
            let (r, g, b) = (over_white(p[0], a), over_white(p[1], a), over_white(p[2], a));
            if (r == 0 && g == 0 && b == 0) || (r == 255 && g == 255 && b == 255) {
                continue;
            }
            let d = |x: i32, y: i32| ((x - y).abs() - THRESHOLD).max(0) as u64;
            sum += d(r, g) + d(r, b) + d(g, b);
            count += 3;
        }
    }
    Ok(count > 0 && sum as f64 / count as f64 <= f64::from(THRESHOLD) / 12.0)
}

/// What a request may carry to the server: Cloudflare cuts anything past 100 MB, and the server takes up to that too.
pub const SEND_MAX: usize = 95 << 20;

/// A page's PNG made as small as it goes without losing a pixel, when it is big: grey (every pixel r = g = b, opaque)
/// as one channel, opaque colour without its alpha. A 2x upscale of a 4460x6400 page came out past
/// 100 MB in colour and never got through (2026-11-22); in grey it is about a third. None: no smaller.
pub fn slimmer_png(png_bytes: &[u8]) -> Option<Vec<u8>> {
    let (w, h, px) = rgba(png_bytes).ok()?;
    let opaque = px.chunks_exact(4).all(|p| p[3] == 255);
    let grey = opaque && px.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]);
    let (data, color): (Vec<u8>, png::ColorType) = if grey {
        (px.chunks_exact(4).map(|p| p[0]).collect(), png::ColorType::Grayscale)
    } else if opaque {
        (px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(), png::ColorType::Rgb)
    } else {
        (px, png::ColorType::Rgba)
    };
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Default);
        enc.set_filter(png::FilterType::Paeth);
        enc.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
        enc.write_header().ok()?.write_image_data(&data).ok()?;
    }
    (out.len() < png_bytes.len()).then_some(out)
}

/// A PNG as RGBA 8-bit: (width, height, pixels).
pub fn rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut dec = png::Decoder::new(png_bytes);
    dec.set_transformations(png::Transformations::EXPAND);
    let mut rd = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; rd.output_buffer_size()];
    let info = rd.next_frame(&mut buf).map_err(|e| e.to_string())?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err("PNG de 16 bits: no lo recorto".into());
    }
    let ch = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        _ => 1,
    };
    let (w, h) = (info.width, info.height);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for row in 0..h as usize {
        for p in buf[row * info.line_size..][..w as usize * ch].chunks_exact(ch) {
            out.extend_from_slice(&match ch {
                4 => [p[0], p[1], p[2], p[3]],
                3 => [p[0], p[1], p[2], 255],
                2 => [p[0], p[0], p[0], p[1]],
                _ => [p[0], p[0], p[0], 255],
            });
        }
    }
    Ok((w, h, out))
}

/// A test page for the upscale bench: screentone dots, hatching and ink lines, grey (r = g = b) or in colour. The
/// models' time does not depend on what is drawn, only on the size, so this stands for a real page.
fn page_png(w: u32, h: u32, color: bool) -> Result<Vec<u8>, String> {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let dot = ((x % 6) as i32 - 3).pow(2) + ((y % 6) as i32 - 3).pow(2) < 5 && (y / 300) % 2 == 0;
            let line = (x + 2 * y) % 97 < 3 || (x * 3 + y) % 211 < 2;
            let base: i32 = if dot { 90 } else { 235 - ((y * 40) / h) as i32 };
            let v = if line { 20 } else { base };
            if color {
                let r = (v + ((x * 60) / w) as i32 - 30).clamp(0, 255) as u8;
                let g = (v - ((y * 50) / h) as i32 + 10).clamp(0, 255) as u8;
                let b = (v + 25 - ((x * 40) / w) as i32).clamp(0, 255) as u8;
                px.extend_from_slice(&[r, g, b]);
            } else {
                let v = v.clamp(0, 255) as u8;
                px.extend_from_slice(&[v, v, v]);
            }
        }
    }
    let mut out = vec![];
    {
        let mut e = png::Encoder::new(&mut out, w, h);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().map_err(|e| e.to_string())?.write_image_data(&px).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// An RGBA picture as a small PNG: invisible pixels cleared (their colour is noise for the compressor).
fn encode_rgba(w: u32, h: u32, mut px: Vec<u8>) -> Result<Vec<u8>, String> {
    for p in px.chunks_exact_mut(4) {
        if p[3] == 0 {
            p.copy_from_slice(&[0, 0, 0, 0]);
        }
    }
    let mut enc_buf = vec![];
    {
        let mut enc = png::Encoder::new(&mut enc_buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Default);
        enc.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
        enc.write_header().map_err(|e| e.to_string())?.write_image_data(&px).map_err(|e| e.to_string())?;
    }
    Ok(enc_buf)
}

/// Capishot's Remove tool changes the layer in place: of `region` (x, y, w, h; clipped to the picture), the pixels of
/// `after` whose colour differs from `before`, the rest transparent (web/local-ai.js changedRegion). -> (png, x, y).
fn changed_png(before: &[u8], after: &[u8], (x, y, w, h): (u32, u32, u32, u32)) -> Result<(Vec<u8>, u32, u32), String> {
    let (bw, bh, b) = rgba(before)?;
    let (fw, fh, a) = rgba(after)?;
    if (bw, bh) != (fw, fh) {
        return Err(format!("el redibujo mide {fw}x{fh}, el recorte {bw}x{bh}"));
    }
    let (x, y) = (x.min(fw.saturating_sub(1)), y.min(fh.saturating_sub(1)));
    let (w, h) = (w.min(fw - x), h.min(fh - y));
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for row in y..y + h {
        let i = ((row * fw + x) * 4) as usize;
        for (p, q) in a[i..i + w as usize * 4].chunks_exact(4).zip(b[i..i + w as usize * 4].chunks_exact(4)) {
            out.extend_from_slice(&[p[0], p[1], p[2], if p[..3] == q[..3] { 0 } else { 255 }]);
        }
    }
    Ok((encode_rgba(w, h, out)?, x, y))
}

/// Capishot's error when it found no GPU, said plainly.
fn gpu_error(e: String) -> String {
    let l = e.to_lowercase();
    if l.contains("adapter") || l.contains("no gpu") || l.contains("gpu not") || l.contains("gpu unavailable") || l.contains("wgpu") {
        format!("{NO_GPU} (Capishot dice: {e})")
    } else {
        e
    }
}

impl Worker {
    /// Capishot ready in `dir`/`work_name` (its own folder: the studio's work and the person's own AI run apart),
    /// DirectML's DLLs in place and Manga LaMa's model here (each run's reply then says where it ran).
    fn prepare(cfg: &Settings, dir: &Path, work_name: &str) -> Result<Worker, String> {
        let sh = state::get();
        sh.set_conn(Conn::Starting("Preparando Capishot".into()));
        let cli = capishot_path(cfg);
        say!("Capishot: {}", cli.display());
        let work = dir.join(work_name);
        let _ = std::fs::create_dir_all(&work);
        let mut w = Worker {
            api: Api::new(cfg),
            cli,
            work,
            pool: vec![],
            parallel: cfg.parallel,
            lama: models::store().dir.join(models::MODELS[models::LAMA].file),
            onnx: None,
            directml: Err("sin preparar".into()),
            device: cfg.device,
            to_send: None,
            gone: Arc::new(AtomicBool::new(false)),
        };
        // before the first Capishot session: each one is told where ONNX Runtime is when it starts
        sh.set_conn(Conn::Starting("Preparando DirectML".into()));
        w.prepare_directml(dir);
        if let (Device::Directml, Err(e)) = (cfg.device, &w.directml) {
            return Err(format!("DirectML no está disponible en este equipo ({e})"));
        }
        sh.set_conn(Conn::Starting("Preparando Manga LaMa".into()));
        w.ensure_lama()?;
        say!("Manga LaMa en {}", lama_label(w.lama_on()));
        sh.update(|s| (s.device, s.lama) = (lama_label(w.lama_on()).into(), w.lama_on()));
        Ok(w)
    }

    fn capi(&mut self) -> Result<&mut Capi, String> {
        self.sessions(1)?;
        Ok(&mut self.pool[0])
    }

    /// At least `n` Capishot sessions running; session i works in its own folder.
    fn sessions(&mut self, n: usize) -> Result<(), String> {
        let lama = self.lama.clone();
        while self.pool.len() < n {
            let dir = self.session_dir(self.pool.len());
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            self.pool.push(Capi::start(&self.cli, &dir, lama.exists().then_some(lama.as_path()), self.onnx.as_deref())?);
        }
        Ok(())
    }

    fn session_dir(&self, i: usize) -> PathBuf {
        if i == 0 { self.work.clone() } else { self.work.join(format!("s{i}")) }
    }

    /// One task; -> the device it ran on (as Capishot says).
    fn run(&mut self, t: &Value) -> Result<Option<String>, String> {
        let s = |k: &str| t[k].as_str().unwrap_or_default().to_string();
        let working = |what: &str, total: usize, stage: &'static str| Conn::Working { what: what.into(), p: s("p"), pg: s("pg"), done: 0, total, detail: String::new(), stage, device: String::new() };
        match t["kind"].as_str() {
            Some("upscale") => {
                say!("Upscale x{}: {} {} {}", t["scale"], s("p"), s("ch"), s("pg"));
                state::get().set_conn(working("Upscale", 0, "download"));
                self.upscale(t)
            }
            Some("redraw") => {
                let n = t["items"].as_array().map_or(0, Vec::len);
                say!("Manga LaMa: {} {} {}, {n} fragmento{}", s("p"), s("ch"), s("pg"), if n == 1 { "" } else { "s" });
                state::get().set_conn(working("Manga LaMa", n, "redraw"));
                self.redraw(t)
            }
            other => Err(format!("tarea desconocida {other:?} (¿hay una versión nueva del programa?)")),
        }
    }

    /// Nobody wants this task any more: [`CANCELLED`].
    fn still_wanted(&self) -> Result<(), String> {
        if self.gone.load(Ordering::Relaxed) { Err(CANCELLED.into()) } else { Ok(()) }
    }

    fn upscale(&mut self, t: &Value) -> Result<Option<String>, String> {
        set_stage("download", "bajando la página", 0, 0);
        let raw = self.api.get_bytes(t["raw"].as_str().ok_or("sin raw")?)?;
        self.still_wanted()?;
        let ext = if raw.starts_with(b"\x89PNG") { "png" } else if raw.get(8..12) == Some(b"WEBP") { "webp" } else { "jpg" };
        let src = self.work.join(format!("raw.{ext}"));
        let out = self.work.join("upscale.png");
        std::fs::write(&src, &raw).map_err(|e| e.to_string())?;
        state::task_note(|n| n.scale = t["scale"].as_u64().unwrap_or(0));
        let src = match size_of(&t["reduce_to"]) {
            Some(to) => self.reduced(&src, to)?,
            None => src,
        };
        let up = self.upscale_raw(&src, t)?;
        self.still_wanted()?;
        set_stage("save", "guardando", 0, 0);
        {
            let fit = size_of(&t["fit_to"]);
            let c = self.capi()?;
            if let Some([w, h]) = fit {
                c.call("image.imageSize", json!({"width": w, "height": h, "resample": "lanczos"}))?;
            }
            c.call("doc.save", json!({"path": out.to_string_lossy()}))?;
            c.close_all();
        }
        if up.ran == Ran::Cpu {
            say!("  ojo: Capishot lo terminó en la CPU (la GPU falló a mitad)");
        }
        let mut png = std::fs::read(&out).map_err(|e| e.to_string())?;
        if png.len() > SEND_MAX / 2 {
            set_stage("save", "comprimiendo", 0, 0);
            if let Some(small) = slimmer_png(&png) {
                say!("  comprimido: {} MB a {} MB", png.len() >> 20, small.len() >> 20);
                png = small;
            }
        }
        if png.len() > SEND_MAX {
            return Err(format!("la página escalada pesa {} MB y no se puede subir (máximo 95 MB): elige una escala menor", png.len() >> 20));
        }
        self.still_wanted()?;
        state::task_png(&png);
        let what = up.res["device"].as_str().map(str::to_string).or_else(|| up.res["model"].as_str().map(|m| format!("modelo {m}")));
        let said = match what {
            Some(w) => format!("{w} · {}", up.ran.label()),
            None => up.ran.label().to_string(),
        };
        // (the page goes up on its own thread while the next one upscales: the upload took as long as the GPU, 12 to 32 MB
        // at about 1 MB/s on the owner's PC, and the GPU waited for it)
        let part_max = t["upload_parts"].as_u64().unwrap_or(0) as usize;
        self.to_send = Some(ToSend { png, upload: t["upload"].as_str().ok_or("sin destino")?.to_string(), part_max, secs: up.secs, ran: up.ran.label().to_string(), said: said.clone() });
        Ok(Some(said))
    }

    /// The picture at `src` reduced to `to` by area averaging (`area_reduce`), as a PNG beside it.
    fn reduced(&mut self, src: &Path, to: [u32; 2]) -> Result<PathBuf, String> {
        set_stage("download", "reduciendo la página", 0, 0);
        let (probe, out) = (self.work.join("probe.png"), self.work.join("reduced.png"));
        let c = self.capi()?;
        c.close_all();
        c.call("doc.open", json!({"path": src.to_string_lossy()}))?;
        let saved = c.call("doc.save", json!({"path": probe.to_string_lossy()}));
        c.close_all();
        saved?;
        let png = std::fs::read(&probe).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&probe);
        let (w, h, px) = rgba(&png)?;
        say!("  reduciendo {w} x {h} a {} x {}", to[0], to[1]);
        let small = area_reduce(&px, w, h, to[0], to[1]);
        std::fs::write(&out, encode_rgba(to[0], to[1], small)?).map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// The upscale of the raw at `src`, its `scale`, `model` and `content` as the person chose them in Capikoma (auto:
    /// by the page); the page is left open, upscaled, in the first session.
    fn upscale_raw(&mut self, src: &Path, asked: &Value) -> Result<Upscaled, String> {
        let scale = asked["scale"].as_u64().unwrap_or(2);
        let model = asked["model"].as_str().filter(|m| !m.is_empty()).unwrap_or("auto");
        let content = asked["content"].as_str().filter(|m| !m.is_empty()).unwrap_or("auto");
        let quality = if model == "fast" { "fast" } else { "best" };
        // (`manga`: MangaJaNai by the height whatever the page is, as Capishot's `auto` on grayscale)
        let (model, content) = if model == "manga" { ("auto", "grayscale") } else { (model, content) };
        let model = upscale_model(model, content, scale, || self.page_is_colour(src))?;
        state::task_note(|n| n.model = model.to_string());
        let tile = asked["tile"].as_u64().filter(|t| *t > 0).map(|t| t as u32);
        let mut params = json!({"scale": scale, "model": model, "content": content, "quality": quality, "output": "replace", "download": true});
        if let Some(t) = tile {
            params["tile"] = json!(t);
        }
        // (a device named by the person: there or nowhere; it says so if it can't)
        match asked["device"].as_str().filter(|d| !d.is_empty()) {
            Some(d) => {
                let working = state::get().status().conn.clone();
                self.ensure(&models::upscales().collect::<Vec<_>>())?;
                state::get().set_conn(working);
                let auto_tile = if d == "wgpu" { wgpu_tile(model, scale) } else { None };
                self.upscale_once(src, &params, d, tile.or(auto_tile))
            }
            None => self.upscale_doc(src, &params, tile.or(wgpu_tile(model, scale))),
        }
    }

    /// Whether the page at `src` is in colour, as Capishot's `image.upscaleAi` decides it: the page Capishot opens,
    /// saved as a PNG, through [`grayscale_png`].
    fn page_is_colour(&mut self, src: &Path) -> Result<bool, String> {
        let probe = self.work.join("probe.png");
        let c = self.capi()?;
        c.close_all();
        c.call("doc.open", json!({"path": src.to_string_lossy()}))?;
        let saved = c.call("doc.save", json!({"path": probe.to_string_lossy()}));
        c.close_all();
        saved?;
        let png = std::fs::read(&probe).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(&probe);
        Ok(!grayscale_png(&png)?)
    }

    /// The upscale, DirectML first, else wgpu with `wgpu_tile`; the page is left open, upscaled, in the first session.
    /// DirectML runs at the model's own tiles: its sessions are built per tile size and kept within ~3 GiB, measured
    /// at those sizes (wgpu's 1024 tiles would not fit and be rebuilt every page). Every upscale runs there (ESRGAN:
    /// MangaJaNai; FDAT: IllustrationJaNai V3; the lite Compact); a DirectML failure sends every later page to wgpu
    /// until a restart.
    fn upscale_doc(&mut self, src: &Path, params: &Value, wgpu_tile: Option<u32>) -> Result<Upscaled, String> {
        // (every upscale `auto` may pick, in the shared folder: Capishot never fetches its own copy; the line goes back to
        // the task after them)
        let working = state::get().status().conn.clone();
        self.ensure(&models::upscales().collect::<Vec<_>>())?;
        state::get().set_conn(working);
        if self.device == Device::Cpu {
            return self.upscale_once(src, params, "cpu", None);
        }
        if self.directml.is_ok() {
            match self.upscale_once(src, params, "directml", None) {
                Ok(up) => return Ok(up),
                Err(e) if e == CANCELLED => return Err(e),
                Err(e) if self.device == Device::Directml => return Err(format!("DirectML falló: {e}")),
                Err(e) => {
                    state::task_note(|n| n.fell_back = true);
                    warn!("  DirectML falló: {e}");
                    warn!("  Sigo con wgpu (más lento) hasta que reinicies el programa.");
                    self.directml = Err(e);
                    // whatever DirectML holds on the GPU goes away with its session
                    self.pool.clear();
                }
            }
        }
        self.upscale_wgpu(src, params, wgpu_tile).map_err(gpu_error)
    }

    /// The upscale on wgpu by name (Capishot's `gpu` would try DirectML again); a Capishot older than DirectML doesn't
    /// know `wgpu`, and its `gpu` is wgpu.
    fn upscale_wgpu(&mut self, src: &Path, params: &Value, tile: Option<u32>) -> Result<Upscaled, String> {
        match self.upscale_once(src, params, "wgpu", tile) {
            Err(e) if e.contains("`device` must be") => self.upscale_once(src, params, "gpu", tile),
            r => r,
        }
    }

    /// One AI upscale of `src` on `device` in the first session (the page left open there, upscaled), its tiles shown
    /// on one console line. A DirectML run that Capishot moves to the CPU (the GPU failed mid-run) is stopped: wgpu
    /// does the page in a fraction of the CPU's time.
    fn upscale_once(&mut self, src: &Path, params: &Value, device: &str, tile: Option<u32>) -> Result<Upscaled, String> {
        let mut p = params.clone();
        p["device"] = json!(device);
        if let Some(t) = tile {
            p["tile"] = json!(t);
        }
        let directml = device == "directml";
        let gone = self.gone.clone();
        let c = self.capi()?;
        c.close_all();
        c.call("doc.open", json!({"path": src.to_string_lossy()}))?;
        let (mut ran, mut shown, mut cancelled) = (Ran::Unknown, false, false);
        let t0 = Instant::now();
        set_stage("upscale", "cargando el modelo", 0, 0);
        let r = c.run_with_progress("image.upscaleAi", p, &mut |_, msg| {
            if gone.load(Ordering::Relaxed) {
                cancelled = true;
                return false;
            }
            if let Some(k) = Ran::from_message(msg) {
                ran = k;
            }
            if directml && ran == Ran::Cpu {
                state::task_note(|n| n.fell_back = true);
                return false;
            }
            if let Some((i, n)) = tile_in(msg) {
                let detail = format!("{}, tile {i} de {n}", ran.label());
                state::task_note(|t| (t.tiles, t.device) = (n, ran.label().to_string()));
                state::get().update(|s| {
                    let name = device_name(ran, &s.device);
                    if let Conn::Working { detail: d, done, total, device, .. } = &mut s.conn {
                        (*d, *done, *total, *device) = (detail, i as usize, n as usize, name);
                    }
                });
                shown = true;
            }
            true
        });
        let secs = t0.elapsed().as_secs_f64();
        if shown {
            say!("  {} · {:.1} s", ran.label(), secs);
        }
        match r {
            Ok(res) => Ok(Upscaled { res, ran, secs }),
            // (the only way to stop it closed its session: the GPU is free, the next task opens another)
            Err(e) if e == STOPPED && cancelled => {
                self.pool.clear();
                Err(CANCELLED.into())
            }
            Err(e) if e == STOPPED => {
                self.pool.clear();
                Err("la GPU falló a mitad y Capishot pasó a la CPU: lo detuve".into())
            }
            Err(e) => Err(e),
        }
    }

    /// The DirectML DLLs in place (Windows), said once at the start; without them the upscale runs on wgpu.
    fn prepare_directml(&mut self, dir: &Path) {
        self.directml = if !cfg!(windows) {
            Err("solo en Windows".into())
        } else if matches!(self.device, Device::Wgpu | Device::Cpu) {
            Err(format!("en Ajustes: {}", self.device.label()))
        } else {
            ensure_onnxruntime(dir).map(|dir| self.onnx = Some(dir))
        };
        let on = match (&self.directml, self.device) {
            (_, Device::Cpu) => "CPU".to_string(),
            (Ok(()), _) => format!("DirectML (ONNX Runtime {ORT_VERSION})"),
            (Err(_), _) => "wgpu".to_string(),
        };
        match &self.directml {
            Ok(()) if self.device == Device::Directml => say!("Upscale: DirectML (ONNX Runtime {ORT_VERSION})"),
            Ok(()) => say!("Upscale: DirectML (ONNX Runtime {ORT_VERSION}); si falla, wgpu"),
            Err(_) if self.device == Device::Cpu => say!("Upscale y Manga LaMa en la CPU"),
            Err(e) => say!("Upscale: wgpu (DirectML no disponible: {e})"),
        }
        state::get().update(|s| s.upscale_on = on);
    }

    /// Where Manga LaMa is asked to run ([`lama_label`]'s tags): DirectML when its DLLs are here, else wgpu (each
    /// run's reply says when it ended on the processor).
    fn lama_on(&self) -> &'static str {
        if self.device == Device::Cpu {
            "cpu"
        } else if self.directml.is_ok() {
            "directml"
        } else {
            "wgpu"
        }
    }

    /// `--bench-upscale`: how long an AI upscale takes on this GPU, 2x and 4x, black-and-white and colour pages, with
    /// the models Capikoma uses, on DirectML and on wgpu, with several tile sizes (bigger tiles: fewer passes, more GPU
    /// memory). Each setting runs twice: the first includes loading the model (and DirectML's sessions); the second is
    /// what every next page costs. The results go to Capikoma (to choose the fastest settings for everyone) and to
    /// bench-upscale.txt next to the program.
    fn bench_upscale(&mut self) -> Result<String, String> {
        let gpu = state::get().status().upscale_on.clone();
        // the raws Capikoma upscales: a black-and-white page of 1000x1500 and a colour one of 760x1200 (SBR's size)
        let pages = [("byn", 1000u32, 1500u32, false), ("color", 760, 1200, true)];
        let mut files = vec![];
        for (name, w, h, color) in pages {
            let f = self.work.join(format!("bench-{name}.png"));
            std::fs::write(&f, page_png(w, h, color)?).map_err(|e| e.to_string())?;
            files.push((name, f, w, h, color));
        }
        let only_quick = std::env::args().any(|a| a == "--quick");
        // DirectML at the model's own tiles (what its sessions are sized for) and one bigger; wgpu as before
        let dml_tiles: &[Option<u32>] = if only_quick { &[None] } else { &[None, Some(512)] };
        let wgpu_tiles: &[Option<u32>] = if only_quick { &[None, Some(512)] } else { &[None, Some(256), Some(512), Some(768), Some(1024)] };
        // (FDAT at Capishot's own tiles only: MangaJaNai's bigger ones are past what it can hold, see `wgpu_tile`)
        let has_dml = self.directml.is_ok();
        let settings_for = |color: bool| -> Vec<(&str, Option<u32>)> {
            let (dml, wgpu): (&[Option<u32>], &[Option<u32>]) = if color { (&[None], &[None]) } else { (dml_tiles, wgpu_tiles) };
            let on_dml = if has_dml { dml } else { &[] };
            on_dml.iter().map(|t| ("directml", *t)).chain(wgpu.iter().map(|t| ("wgpu", *t))).collect()
        };
        let dml_state = match &self.directml {
            Ok(()) => format!("ONNX Runtime {ORT_VERSION}"),
            Err(e) => format!("no disponible ({e})"),
        };
        let mut rows: Vec<Value> = vec![];
        let mut text = format!("Capikoma {}, upscale en {gpu}\nDirectML: {dml_state}\n", env!("CARGO_PKG_VERSION"));
        for (name, f, w, h, color) in &files {
            let settings = settings_for(*color);
            for scale in [2u64, 4] {
                let models: Vec<String> = if *color {
                    vec![models::colour_upscale(scale).into()]
                } else {
                    vec!["auto".into()]
                };
                for model in &models {
                    for (device, tile) in &settings {
                        let label = format!("{name} {w}x{h} x{scale} {model} {device} tile {}", tile.map_or("auto".into(), |t| t.to_string()));
                        // on its own line: the tiles are counted below it
                        say!("  {label}:");
                        let params = json!({"scale": scale, "model": model, "quality": "best", "output": "replace", "download": true, "keepLoaded": true});
                        let mut times = vec![];
                        let mut used = String::new();
                        let mut error = None;
                        for _ in 0..2 {
                            let r = if *device == "directml" { self.upscale_once(f, &params, "directml", *tile) } else { self.upscale_wgpu(f, &params, *tile).map_err(gpu_error) };
                            match r {
                                Ok(up) => {
                                    times.push(up.secs);
                                    used = format!("{} {}", up.res["model"].as_str().unwrap_or(""), up.ran.label()).trim().to_string();
                                }
                                Err(e) => {
                                    error = Some(e);
                                    break;
                                }
                            }
                            self.capi()?.close_all();
                        }
                        if error.is_some() {
                            // a failed run can leave the session broken (out of GPU memory): a fresh one for the next
                            self.pool.clear();
                        }
                        let line = match (&error, times.as_slice()) {
                            (Some(e), _) => format!("falló: {}", e.chars().take(160).collect::<String>()),
                            (None, [a, b]) => format!("{b:.1} s (primera {a:.1} s) {used}"),
                            _ => "sin medida".into(),
                        };
                        say!("    {line}");
                        text.push_str(&format!("{label}: {line}\n"));
                        rows.push(json!({"page": name, "w": w, "h": h, "scale": scale, "model": model, "device": device, "tile": tile, "first": times.first(), "secs": times.get(1), "used": used, "error": error}));
                    }
                }
            }
        }
        text.push_str(&fastest(&rows, &files.iter().map(|f| f.0).collect::<Vec<_>>()));
        let _ = self.api.post_json("api/gpu/bench", &json!({"version": env!("CARGO_PKG_VERSION"), "gpu": gpu, "directml": dml_state, "rows": rows}));
        Ok(text)
    }

    /// Models in the shared folder ([`crate::models`]): fetched by the app's one download (a file the welcome or the
    /// editor is already fetching is waited for), the line saying how far it is.
    fn ensure(&mut self, which: &[usize]) -> Result<(), String> {
        let store = models::store();
        if which.iter().all(|&i| store.have(i).here()) {
            return Ok(());
        }
        say!("  descargando los modelos de IA (una sola vez)");
        store.wait(which, |s| {
            let (done, total): (u64, u64) = which.iter().map(|&i| (s.have[i].bytes(s.sizes[i]), s.sizes[i])).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let what = if which == [models::LAMA] { "Manga LaMa" } else { "los modelos de IA" };
            state::get().set_conn(Conn::Starting(format!("Descargando {what}, {} % de {} MB", done * 100 / total.max(1), total >> 20)));
        })?;
        // the sessions started before have no weights: new ones get them
        self.pool.clear();
        Ok(())
    }

    fn ensure_lama(&mut self) -> Result<(), String> {
        self.ensure(&[models::LAMA])
    }

    /// Fragments of a page, each in its own crop of the clean view: redrawn and sent back as the crop of what
    /// changed, with its place on the page. Capikoma puts them in the PSD when the page's last one arrives.
    /// The network overlaps the GPU: every crop of the task is downloaded at once at the start, and each result is
    /// sent in the background while the GPU does the next one.
    fn redraw(&mut self, t: &Value) -> Result<Option<String>, String> {
        let items = t["items"].as_array().cloned().unwrap_or_default();
        if items.is_empty() {
            return Ok(None);
        }
        self.ensure_lama()?;
        let upload = t["upload"].as_str().ok_or("sin destino")?.to_string();
        let t_start = Instant::now();
        // 1. the crops, all at once
        let crops: Vec<Result<Vec<u8>, String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = items
                .iter()
                .map(|it| {
                    let api = self.api.clone();
                    // PNG, not the JPEG the server offers: what changed is found by comparing pixels
                    let src = it["src"].as_str().unwrap_or_default().replace("&fmt=jpg", "");
                    sc.spawn(move || api.get_bytes(&src))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("descarga interrumpida".into()))).collect()
        });
        let t_down = t_start.elapsed().as_secs_f64();
        let down: usize = crops.iter().filter_map(|c| c.as_ref().ok()).map(Vec::len).sum();
        // 2. the sender, in the background
        let (tx, rx) = std::sync::mpsc::channel::<(String, Vec<u8>)>();
        let api = self.api.clone();
        let sender = std::thread::spawn(move || -> Result<(usize, f64), String> {
            let (mut sent, mut secs) = (0usize, 0.0);
            for (q, png) in rx {
                let u0 = Instant::now();
                api.post_png(&q, &png)?;
                sent += png.len();
                secs += u0.elapsed().as_secs_f64();
            }
            Ok((sent, secs))
        });
        // 3. the GPU: the fragments shared out over the sessions (one computes while another opens or saves)
        let n = self.parallel.min(items.len()).max(1);
        self.sessions(n)?;
        let dirs: Vec<PathBuf> = (0..n).map(|i| self.session_dir(i)).collect();
        let todo = std::sync::Mutex::new(items.iter().cloned().zip(crops).enumerate().collect::<std::collections::VecDeque<_>>());
        let lama_on = self.lama_on();
        let devices = std::sync::Mutex::new(Vec::<&'static str>::new());
        let failed = std::sync::Mutex::new(None::<String>);
        let total = items.len();
        std::thread::scope(|sc| {
            for (c, dir) in self.pool.iter_mut().take(n).zip(&dirs) {
                let (tx, todo, devices, failed, upload) = (tx.clone(), &todo, &devices, &failed, &upload);
                sc.spawn(move || loop {
                    if failed.lock().unwrap().is_some() {
                        return;
                    }
                    let Some((i, (it, bytes))) = todo.lock().unwrap().pop_front() else { return };
                    match redraw_one(c, dir, &it, bytes, lama_on) {
                        Ok(None) => {}
                        Ok(Some(done)) => {
                            say!(
                                "  fragmento {} ({} de {total}): Manga LaMa en {}: {:.2} s · abrir {:.2} · seleccionar {:.2} · guardar {:.2} s",
                                done.name.trim_start_matches("fragment_"),
                                i + 1,
                                done.said(),
                                done.t_lama,
                                done.t_open,
                                done.t_select,
                                done.t_save
                            );
                            devices.lock().unwrap().push(done.device);
                            let sh = state::get();
                            sh.update(|s| {
                                s.last_fragment = Some((done.t_lama, done.device));
                                done.ran_on(s);
                                if let Conn::Working { done: d, .. } = &mut s.conn {
                                    *d += 1;
                                }
                            });
                            sh.count(1, 0, done.t_lama);
                            let q = format!("{upload}&name={}&x={}&y={}&device={}{}", done.name, done.x, done.y, done.device, if done.nothing { "&nothing=true" } else { "" });
                            if tx.send((q, done.png)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            *failed.lock().unwrap() = Some(e);
                            return;
                        }
                    }
                });
            }
        });
        let result: Result<(), String> = match failed.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        let device = lama_summary(&devices.into_inner().unwrap());
        drop(tx);
        let sent = sender.join().unwrap_or_else(|_| Err("el envío se interrumpió".into()));
        result?;
        let (up, t_up) = sent?;
        say!("  bajado {} KB en {:.1} s, enviado {} KB ({:.1} s, en paralelo con la GPU) · {n} sesiones de Capishot", down >> 10, t_down, up >> 10, t_up);
        Ok(device)
    }
}

/// The fastest setting per page kind and scale, on DirectML and on wgpu, and how many times faster DirectML is.
fn fastest(rows: &[Value], pages: &[&str]) -> String {
    let mut text = String::from("\nLo más rápido (segunda pasada):\n");
    for name in pages {
        for scale in [2u64, 4] {
            let best = |device: &str| {
                rows.iter()
                    .filter(|r| r["page"] == *name && r["scale"] == scale && r["device"] == device && r["secs"].is_f64())
                    .min_by(|a, b| a["secs"].as_f64().unwrap_or(f64::MAX).total_cmp(&b["secs"].as_f64().unwrap_or(f64::MAX)))
            };
            let (dml, wgpu) = (best("directml"), best("wgpu"));
            for (label, b) in [("DirectML", dml), ("wgpu", wgpu)] {
                if let Some(b) = b {
                    text.push_str(&format!("  {name} x{scale} {label}: {:.1} s con {} tile {}\n", b["secs"].as_f64().unwrap_or(0.0), b["model"].as_str().unwrap_or(""), b["tile"]));
                }
            }
            if let (Some(d), Some(w)) = (dml.and_then(|r| r["secs"].as_f64()), wgpu.and_then(|r| r["secs"].as_f64())) {
                if d > 0.0 {
                    text.push_str(&format!("  {name} x{scale}: DirectML {:.1} veces más rápido que wgpu\n", w / d));
                }
            }
        }
    }
    text
}

// ---- DirectML: ONNX Runtime's DLLs, fetched once from Microsoft's NuGet packages

/// ONNX Runtime with DirectML (Capishot's `ort` needs 1.24 or later) and the DirectML it is made with (its nuspec's
/// dependency): moving to another version is a new folder, fetched once.
const ORT_VERSION: &str = "1.24.4";
const DML_VERSION: &str = "1.15.4";

/// (package, file inside it, name in the folder) for each DLL, x64: what Capishot loads (its own Windows package ships
/// these two; DirectML is built into this ONNX Runtime, no provider library).
fn onnxruntime_files() -> [(String, &'static str, &'static str); 2] {
    let ort = format!("https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/{ORT_VERSION}/microsoft.ml.onnxruntime.directml.{ORT_VERSION}.nupkg");
    let dml = format!("https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/{DML_VERSION}/microsoft.ai.directml.{DML_VERSION}.nupkg");
    [(ort, "runtimes/win-x64/native/onnxruntime.dll", "onnxruntime.dll"), (dml, "bin/x64-win/DirectML.dll", "DirectML.dll")]
}

/// ONNX Runtime and DirectML: installed with the app (beside it, the one set its editor loads too), else `onnxruntime-dml/<version>/` in the data folder, fetched the
/// first time (about 16 MB). Each file is written whole or not at all, so a folder with all of them is ready.
fn ensure_onnxruntime(dir: &Path) -> Result<PathBuf, String> {
    let files = onnxruntime_files();
    let program = crate::config::program_dir();
    if files.iter().all(|(_, _, name)| program.join(name).is_file()) {
        return Ok(program);
    }
    let dest = dir.join("onnxruntime-dml").join(ORT_VERSION);
    if files.iter().all(|(_, _, name)| dest.join(name).is_file()) {
        return Ok(dest);
    }
    say!("Preparando DirectML para el upscale rápido (una sola vez, ~16 MB de NuGet, de Microsoft)…");
    std::fs::create_dir_all(&dest).map_err(|e| format!("no pude crear {}: {e}", dest.display()))?;
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(120)).build();
    for (url, inside, name) in &files {
        let path = dest.join(name);
        if path.is_file() {
            continue;
        }
        say!("  descargando {name}");
        let bytes = zip_entry(&mut |r| http_range(&agent, url, r), inside).map_err(|e| format!("{name}: {e}"))?;
        let part = path.with_extension("part");
        std::fs::write(&part, &bytes).map_err(|e| format!("no pude escribir {}: {e}", part.display()))?;
        std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
    }
    Ok(dest)
}

/// A byte range of a file: its last `n` bytes, or `n` bytes from an offset.
#[derive(Clone, Copy, Debug)]
enum Bytes {
    Last(u64),
    At(u64, u64),
}

/// A range of `url` (NuGet's CDN answers ranges).
fn http_range(agent: &ureq::Agent, url: &str, r: Bytes) -> Result<Vec<u8>, String> {
    let (range, n) = match r {
        Bytes::Last(n) => (format!("bytes=-{n}"), n),
        Bytes::At(at, n) => (format!("bytes={at}-{}", at + n.max(1) - 1), n),
    };
    let resp = agent.get(url).set("Range", &range).call().map_err(why)?;
    if resp.status() != 206 {
        return Err(format!("el servidor no da partes del archivo (HTTP {})", resp.status()));
    }
    let mut b = vec![];
    resp.into_reader().take(n).read_to_end(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}

fn u16_at(b: &[u8], i: usize) -> Option<u64> {
    Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?) as u64)
}

fn u32_at(b: &[u8], i: usize) -> Option<u64> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?) as u64)
}

/// One file out of a zip read by ranges (a NuGet package is a zip): only its index and that file are downloaded,
/// not the package (DirectML's is 200 MB for a 9 MB DLL). Checked against the zip's size and CRC-32.
fn zip_entry(read: &mut dyn FnMut(Bytes) -> Result<Vec<u8>, String>, name: &str) -> Result<Vec<u8>, String> {
    let bad = |what: &str| format!("paquete raro ({what})");
    // the end record: 22 bytes plus a comment of up to 64 KB
    let tail = read(Bytes::Last(22 + 0xffff))?;
    let end = (0..tail.len().saturating_sub(21)).rev().find(|&i| tail[i..].starts_with(b"PK\x05\x06")).ok_or_else(|| bad("sin índice"))?;
    let (cd_size, cd_at) = (u32_at(&tail, end + 12).unwrap_or(0), u32_at(&tail, end + 16).unwrap_or(0));
    if cd_size == 0xffff_ffff || cd_at == 0xffff_ffff {
        return Err(bad("zip64"));
    }
    let cd = read(Bytes::At(cd_at, cd_size))?;
    let mut i = 0;
    while cd.get(i..i + 4) == Some(b"PK\x01\x02") {
        let field = |o: usize, four: bool| if four { u32_at(&cd, i + o) } else { u16_at(&cd, i + o) };
        let (Some(method), Some(crc), Some(packed), Some(size), Some(n), Some(m), Some(k), Some(at)) =
            (field(10, false), field(16, true), field(20, true), field(24, true), field(28, false), field(30, false), field(32, false), field(42, true))
        else {
            return Err(bad("índice cortado"));
        };
        let (n, m, k) = (n as usize, m as usize, k as usize);
        if cd.get(i + 46..i + 46 + n) == Some(name.as_bytes()) {
            let local = read(Bytes::At(at, 30))?;
            if !local.starts_with(b"PK\x03\x04") {
                return Err(bad("cabecera"));
            }
            let skip = 30 + u16_at(&local, 26).unwrap_or(0) + u16_at(&local, 28).unwrap_or(0);
            let data = read(Bytes::At(at + skip, packed))?;
            if data.len() as u64 != packed {
                return Err(format!("la descarga se cortó ({} de {packed} bytes)", data.len()));
            }
            let out = match method {
                0 => data,
                8 => miniz_oxide::inflate::decompress_to_vec_with_limit(&data, size as usize).map_err(|e| bad(&format!("deflate {:?}", e.status)))?,
                other => return Err(bad(&format!("compresión {other}"))),
            };
            if out.len() as u64 != size || crc32fast::hash(&out) != crc as u32 {
                return Err("el archivo bajado no coincide con el paquete (CRC)".into());
            }
            return Ok(out);
        }
        i += 46 + n + m + k;
    }
    Err(format!("{name} no está en el paquete"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_grey_page_goes_as_one_channel_with_every_pixel_kept() {
        let png = super::page_png(600, 800, false).unwrap();
        let small = super::slimmer_png(&png).expect("smaller");
        assert!(small.len() * 2 < png.len(), "{} vs {}", small.len(), png.len());
        assert_eq!(super::rgba(&small).unwrap(), super::rgba(&png).unwrap());
        // (a colour page keeps its colour)
        let c = super::page_png(300, 400, true).unwrap();
        let back = super::slimmer_png(&c).map(|s| super::rgba(&s).unwrap()).unwrap_or_else(|| super::rgba(&c).unwrap());
        assert_eq!(back, super::rgba(&c).unwrap());
    }

    #[test]
    fn reducing_averages_what_each_pixel_covers() {
        // (a block of 2 by 2, at 2 times: the blocks' own values back, exactly)
        let block = |v: u8| [v, v, v, 255];
        let mut px = vec![];
        for row in [[10u8, 200], [10, 200], [90, 30], [90, 30]] {
            for v in row {
                px.extend(block(v));
                px.extend(block(v));
            }
        }
        assert_eq!(super::area_reduce(&px, 4, 4, 2, 2), [block(10), block(200), block(90), block(30)].concat());
        // (3 to 2: the one in the middle shared half and half)
        let row: Vec<u8> = [0u8, 100, 200].into_iter().flat_map(block).collect();
        let got = super::area_reduce(&row, 3, 1, 2, 1);
        assert_eq!(&got[..4], &block(33)[..]);
        assert_eq!(&got[4..8], &block(167)[..]);
        // (a flat page stays flat, the sizes as asked, a page's worth of them)
        let flat = vec![77u8; 2957 * 40 * 4];
        let small = super::area_reduce(&flat, 2957, 40, 902, 12);
        assert_eq!(small.len(), 902 * 12 * 4);
        assert!(small.iter().all(|v| v.abs_diff(77) <= 1));
        assert_eq!(super::size_of(&serde_json::json!([902, 1234])), Some([902, 1234]));
        assert_eq!(super::size_of(&serde_json::Value::Null), None);
    }

    #[test]
    fn the_beat_says_the_task_and_how_far() {
        use super::{beat_body, beat_due, device_name, percent_in, BEAT_EVERY, BEAT_MOVED, Ran};
        let working = |stage: &'static str, done, total| crate::state::Conn::Working { what: "Upscale".into(), p: "w".into(), pg: "1".into(), done, total, detail: String::new(), stage, device: "DirectML".into() };
        let a = beat_body("u7", &working("upscale", 121, 192)).unwrap();
        assert_eq!(a, serde_json::json!({"id": "u7", "stage": "upscale", "done": 121, "total": 192, "device": "DirectML"}));
        assert!(beat_body("u7", &crate::state::Conn::Waiting).is_none(), "not on a task: nothing");
        assert_eq!(beat_body("u7", &crate::state::Conn::Yielding).unwrap()["stage"], "wait");
        let models = crate::state::Conn::Starting("Descargando los modelos de IA, 42 % de 600 MB".into());
        assert_eq!(beat_body("u7", &models).unwrap()["done"], 42);
        assert_eq!(percent_in("Preparando"), 0);
        // when
        let b = beat_body("u7", &working("upscale", 122, 192)).unwrap();
        let send = beat_body("u7", &working("send", 0, 40)).unwrap();
        assert!(beat_due(None, &a), "the first at once");
        assert!(!beat_due(Some((&a, BEAT_MOVED / 2)), &b), "moved, but just now");
        assert!(beat_due(Some((&a, BEAT_MOVED)), &b), "moved: soon");
        assert!(!beat_due(Some((&a, BEAT_EVERY / 2)), &a), "the same: not yet");
        assert!(beat_due(Some((&a, BEAT_EVERY)), &a), "the same, long after: still there");
        assert!(beat_due(Some((&a, BEAT_MOVED / 4)), &send), "a new stage at once");
        // the device's name
        assert_eq!(device_name(Ran::DirectMl, "NVIDIA GeForce RTX 3060 Ti (DirectML)"), "NVIDIA GeForce RTX 3060 Ti (DirectML)");
        assert_eq!(device_name(Ran::Wgpu, "NVIDIA GeForce RTX 3060 Ti (DirectML)"), "wgpu");
        assert_eq!(device_name(Ran::Cpu, "CPU"), "CPU");
    }

    use super::*;

    #[test]
    fn capishot_moving_an_upscale_to_the_processor_is_seen() {
        // an upscale's progress lines: Capishot's own when the GPU fails
        assert_eq!(Ran::from_message("Switching to the CPU (2 of 3)"), Some(Ran::Cpu));
        assert_eq!(Ran::from_message("Remove"), None);
        // IllustrationJaNai V3's lines, its name with brackets of its own
        let v3 = "Upscaling with IllustrationJaNai V3 detail 4x (colour) (GPU, DirectML) (tile 3 of 60)";
        assert_eq!(Ran::from_message(v3), Some(Ran::DirectMl));
        assert_eq!(tile_in(v3), Some((3, 60)));
        assert_eq!(Ran::from_message("Upscaling with IllustrationJaNai V3 detail 2x (colour) (CPU) (tile 3 of 4)"), Some(Ran::Cpu));
        assert_eq!(Ran::from_message(""), None);
        assert_eq!(lama_summary(&["directml", "directml"]).as_deref(), Some("Manga LaMa en GPU (DirectML)"));
        assert_eq!(lama_summary(&["wgpu"]).as_deref(), Some("Manga LaMa en GPU (wgpu)"));
        assert_eq!(lama_summary(&["cpu", "cpu"]).as_deref(), Some("Manga LaMa en CPU"));
        assert_eq!(lama_summary(&["directml", "cpu", "directml"]).as_deref(), Some("Manga LaMa en CPU (1 de 3 fragmentos)"));
        assert_eq!(lama_summary(&[]), None);
    }

    #[test]
    fn colour_pages_go_to_illustrationjanai_v3_detail() {
        let page = |colour: bool| move || Ok(colour);
        assert_eq!(upscale_model("auto", "auto", 2, page(true)).unwrap(), "illustrationjanai-v3-detail-2x");
        assert_eq!(upscale_model("auto", "auto", 4, page(true)).unwrap(), "illustrationjanai-v3-detail-4x");
        assert_eq!(upscale_model("auto", "auto", 4, page(false)).unwrap(), "auto");
        // what Capikoma says the page is, without looking
        let unseen = || -> Result<bool, String> { panic!("looked at the page") };
        assert_eq!(upscale_model("auto", "color", 2, unseen).unwrap(), "illustrationjanai-v3-detail-2x");
        assert_eq!(upscale_model("auto", "grayscale", 2, unseen).unwrap(), "auto");
        // the person's own choice, and the lite model
        assert_eq!(upscale_model("mangajanai-v1-2x-1500p", "auto", 2, unseen).unwrap(), "mangajanai-v1-2x-1500p");
        assert_eq!(upscale_model("fast", "auto", 4, unseen).unwrap(), "auto");
        assert!(upscale_model("auto", "auto", 2, || Err("no abre".into())).is_err());
        // on wgpu: Capishot's tiles for FDAT, big ones for ESRGAN
        assert_eq!(wgpu_tile("illustrationjanai-v3-detail-4x", 4), None);
        assert_eq!(wgpu_tile("auto", 2), Some(1024));
        assert_eq!(wgpu_tile("auto", 4), Some(512));
    }

    #[test]
    fn grayscale_is_capishots_test() {
        use png::ColorType::{Grayscale, Rgb, Rgba};
        let gray = |c, n, px: &[u8]| grayscale_png(&png_of(n, 1, c, px)).unwrap();
        // Capishot's own cases (mangajanai.rs: grayscale_detection)
        assert!(gray(Rgb, 3, &[10, 10, 10, 200, 200, 200, 0, 0, 0]));
        assert!(gray(Rgb, 1, &[100, 110, 105]));
        assert!(!gray(Rgb, 2, &[200, 30, 30, 20, 200, 30]));
        assert!(!gray(Rgb, 2, &[0, 0, 0, 255, 255, 255]));
        // a Grayscale document always is, even only black and white
        assert!(gray(Grayscale, 2, &[0, 255]));
        // over white: a see-through red pixel is a pale pink, still colour; a fully clear one is white (left out)
        assert!(!gray(Rgba, 2, &[255, 0, 0, 128, 90, 90, 90, 255]));
        assert!(gray(Rgba, 2, &[255, 0, 0, 0, 90, 90, 90, 255]));
        // the mean of the differences past 12, at most 1: a slight tint is grayscale, a little more is not
        assert!(gray(Rgb, 1, &[100, 113, 100]));
        assert!(!gray(Rgb, 1, &[100, 114, 100]));
    }

    /// The worker's own path with a real Capishot on the CPU: a colour page on V3 detail, a grayscale one on MangaJaNai
    /// by height, a model named in Capikoma as it is.
    /// `CAPIKOMA_TEST_CLI=<capishot-cli> CAPIKOMA_TEST_PAGES=<dir with qsbr.png, qdn.png> CAPIKOMA_DATA=<dir with every
    /// model in models/> cargo test -p capikoma-core real_upscale -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a capishot-cli and the models"]
    fn real_upscale_takes_the_right_model() {
        let dir = crate::config::data_dir();
        let pages = PathBuf::from(std::env::var("CAPIKOMA_TEST_PAGES").expect("CAPIKOMA_TEST_PAGES"));
        let mut cfg = Settings::load(&dir).0;
        (cfg.server, cfg.token, cfg.device, cfg.capishot) = ("http://127.0.0.1:9".into(), "vw_test".into(), Device::Cpu, std::env::var("CAPIKOMA_TEST_CLI").expect("CAPIKOMA_TEST_CLI"));
        state::init(cfg.clone(), None, false);
        let mut w = Worker::prepare(&cfg, &dir, "work").unwrap();
        let mut run = |page: &str, asked: Value, want: &str| {
            let src = w.work.join(page);
            std::fs::copy(pages.join(page), &src).unwrap();
            let up = w.upscale_raw(&src, &asked).unwrap();
            println!("{page} {asked}: {} on {} in {:.1} s", up.res["model"], up.res["device"], up.secs);
            assert_eq!(up.res["model"], want);
            w.capi().unwrap().close_all();
        };
        run("qsbr.png", json!({"scale": 2}), "illustrationjanai-v3-detail-2x");
        run("qsbr.png", json!({"scale": 4}), "illustrationjanai-v3-detail-4x");
        run("qdn.png", json!({"scale": 2}), "mangajanai-v1-2x-1200p");
        run("qdn.png", json!({"scale": 2, "model": "illustrationjanai-v3-detail-2x"}), "illustrationjanai-v3-detail-2x");
    }

    /// Our test on the PNG Capishot saves against Capishot's own answer in `image.upscaleAi`, on real pages and the odd
    /// ones (only black and white, tints at the threshold, see-through, palettes, JPEG, WebP): the lite model on the CPU,
    /// small pages. `CAPIKOMA_TEST_CLI=<capishot-cli> CAPIKOMA_TEST_PAGES=<dir> CAPIKOMA_DATA=<dir with
    /// models/realesr-animevideov3-f16.safetensors> cargo test -p capikoma-core agrees_with -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a capishot-cli"]
    fn the_colour_test_agrees_with_capishots() {
        let pages = PathBuf::from(std::env::var("CAPIKOMA_TEST_PAGES").expect("CAPIKOMA_TEST_PAGES"));
        let cli = PathBuf::from(std::env::var("CAPIKOMA_TEST_CLI").expect("CAPIKOMA_TEST_CLI"));
        let root = std::path::absolute(&pages).unwrap().parent().unwrap().to_path_buf();
        let mut c = Capi::start(&cli, &root, None, None).unwrap();
        let probe = root.join("probe-agree.png");
        let mut names: Vec<_> = std::fs::read_dir(&pages).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        let (mut seen, mut differ) = (0, vec![]);
        for f in names {
            c.close_all();
            c.call("doc.open", json!({"path": f.to_string_lossy()})).unwrap();
            c.call("doc.save", json!({"path": probe.to_string_lossy()})).unwrap();
            let ours = grayscale_png(&std::fs::read(&probe).unwrap()).unwrap();
            c.close_all();
            c.call("doc.open", json!({"path": f.to_string_lossy()})).unwrap();
            let r = c.run("image.upscaleAi", json!({"scale": 2, "quality": "fast", "device": "cpu", "output": "replace"})).unwrap();
            let theirs = r["content"] == "grayscale";
            println!("{:?}: ours {ours}, Capishot {} ({})", f.file_name().unwrap(), theirs, r["content"]);
            seen += 1;
            if ours != theirs {
                differ.push(f);
            }
        }
        let _ = std::fs::remove_file(&probe);
        assert!(seen > 0);
        assert!(differ.is_empty(), "{differ:?}");
    }

    #[test]
    fn no_gpu_is_said_plainly() {
        assert!(gpu_error("wgpu: no adapter found".into()).starts_with(NO_GPU));
        assert!(!gpu_error("select.lasso: bad points".into()).starts_with(NO_GPU));
    }

    #[test]
    fn the_device_shown_is_the_one_the_reply_named() {
        let mut s = state::Status {
            conn: Conn::Waiting,
            device: "GPU (DirectML)".into(),
            lama: "directml",
            upscale_on: String::new(),
            last_fragment: None,
            last_upscale: None,
            today: Default::default(),
            error: false,
            did: Default::default(),
        };
        let done = |device, runtime: &str| Redrawn { name: "f".into(), png: vec![], x: 0, y: 0, device, nothing: false, runtime: runtime.into(), t_open: 0.0, t_select: 0.0, t_lama: 0.0, t_save: 0.0 };
        done("directml", "NVIDIA GeForce RTX 3060 Ti (DirectML)").ran_on(&mut s);
        assert_eq!((s.device.as_str(), s.lama), ("NVIDIA GeForce RTX 3060 Ti (DirectML)", "directml"));
        // the GPU failed mid-run and the reply said cpu: the tag follows the reply, not the name
        done("cpu", "NVIDIA GeForce RTX 3060 Ti (DirectML)").ran_on(&mut s);
        assert_eq!(s.lama, "cpu");
        // a Capishot without the reply's device: the label of where it ran
        done("cpu", "").ran_on(&mut s);
        assert_eq!(s.device, "CPU");
    }

    fn png_of(w: u32, h: u32, color: png::ColorType, px: &[u8]) -> Vec<u8> {
        let mut out = vec![];
        {
            let mut e = png::Encoder::new(&mut out, w, h);
            e.set_color(color);
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(px).unwrap();
        }
        out
    }

    #[test]
    fn the_region_sent_covers_every_run_of_the_remove_tool() {
        assert_eq!(touched(&json!({"damage": [1.4, 2, 30, 40]})), Some((1, 2, 30, 40)));
        assert_eq!(touched(&json!({"region": [5, 5, 0, 9]})), None);
        assert_eq!(touched(&json!({})), None);
        assert_eq!(union_box(Some((10, 10, 50, 50)), Some((20, 40, 50, 30))), Some((10, 10, 60, 60)));
        assert_eq!(union_box(None, Some((1, 2, 3, 4))), Some((1, 2, 3, 4)));
        assert_eq!(union_box(None, None), None);
    }

    #[test]
    fn only_the_pixels_the_remove_tool_changed_go_back_in_its_region() {
        // the crop as the server sends it (grey), the document as Capishot saves it (RGBA): two pixels changed
        let (w, h) = (10u32, 8u32);
        let grey: Vec<u8> = (0..w * h).map(|i| (i * 3) as u8).collect();
        let mut after: Vec<u8> = grey.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let at = |x: u32, y: u32| ((y * w + x) * 4) as usize;
        after[at(4, 3)] = 1;
        after[at(6, 5) + 2] = 2;
        let (png, x, y) = changed_png(&png_of(w, h, png::ColorType::Grayscale, &grey), &png_of(w, h, png::ColorType::Rgba, &after), (3, 2, 4, 5)).unwrap();
        assert_eq!((x, y), (3, 2));
        let (cw, ch, px) = rgba(&png).unwrap();
        assert_eq!((cw, ch), (4, 5));
        let a = |x: u32, y: u32| &px[((y * cw + x) * 4) as usize..][..4];
        assert_eq!(a(1, 1), &[1, after[at(4, 3) + 1], after[at(4, 3) + 2], 255]);
        assert_eq!(a(3, 3)[3], 255, "last column, the blue one");
        assert_eq!(a(0, 0), &[0, 0, 0, 0], "unchanged: transparent");
        assert_eq!(px.chunks_exact(4).filter(|p| p[3] == 255).count(), 2);
        // a region past the edge is clipped; none said: the whole crop
        let b = png_of(w, h, png::ColorType::Grayscale, &grey);
        assert_eq!(changed_png(&b, &b, (8, 6, 9, 9)).map(|(p, x, y)| (rgba(&p).unwrap().0, x, y)), Ok((2, 8, 6)));
        // (nothing changed: all transparent, what redraw_one tells the server instead of sending)
        assert!(rgba(&changed_png(&b, &b, (0, 0, u32::MAX, u32::MAX)).unwrap().0).unwrap().2.chunks_exact(4).all(|p| p[3] == 0));
        assert!(!said_changed(&json!({"changed": false})) && said_changed(&json!({"damage": [0, 0, 2, 2]})));
        assert_eq!(changed_png(&b, &b, (0, 0, u32::MAX, u32::MAX)).map(|(p, ..)| rgba(&p).unwrap().1), Ok(h));
        assert!(changed_png(&b, &png_of(2, 2, png::ColorType::Grayscale, &[0; 4]), (0, 0, 2, 2)).is_err());
    }

    #[test]
    fn the_remove_tool_runs_on_exactly_the_mask_as_in_the_browser() {
        let polys = json!([[[10, 10], [50, 10], [50, 40], [10, 40]], [60, 60, 80, 60, 80, 90], [[1, 1]]]);
        let holes = json!([[[20, 20], [30, 20], [30, 30]]]);
        let sel = mask_selection(&polys, &holes);
        assert_eq!(sel.iter().map(|p| p["mode"].as_str().unwrap()).collect::<Vec<_>>(), ["replace", "add", "subtract"]);
        assert_eq!(sel[0]["points"], json!([[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0], [10.0, 10.0]]));
        assert_eq!(sel[1]["points"], json!([[60.0, 60.0], [80.0, 60.0], [80.0, 90.0], [60.0, 60.0]]), "flat lists too, closed");
        assert!(sel.iter().all(|p| p["antiAlias"] == true));
        assert!(mask_selection(&json!([]), &holes).is_empty(), "no hole without an outline");
        let p = remove_params(&polys).unwrap();
        for (k, v) in [("ai", json!(true)), ("model", json!("manga-lama")), ("quality", json!("best")), ("allowDownload", json!(true)), ("keepLoaded", json!(true)), ("sampleAllLayers", json!(false)), ("newLayer", json!(false)), ("closeLoops", json!(true))] {
            assert_eq!(p[k], v, "{k}");
        }
        assert!(p["device"].is_null(), "its device is where the worker runs Manga LaMa (remove_lama)");
        let strokes = p["strokes"].as_array().unwrap();
        assert_eq!(strokes.len(), 2, "a one-point outline is no stroke");
        assert_eq!(strokes[0], json!({"points": sel[0]["points"], "size": 4, "hardness": 100, "spacing": 5}));
        assert!(remove_params(&json!([[[1, 1]]])).is_none());
    }

    #[test]
    fn capishots_progress_says_where_the_upscale_runs_and_its_tiles() {
        assert_eq!(Ran::from_message("Upscaling with 2x MangaJaNai (GPU, DirectML) (tile 3 of 12)"), Some(Ran::DirectMl));
        assert_eq!(Ran::from_message("Upscaling with 2x MangaJaNai (GPU, DiscreteGpu(0)) (tile 1 of 4)"), Some(Ran::Wgpu));
        assert_eq!(Ran::from_message("Upscaling with 2x MangaJaNai (CPU) (tile 1 of 4)"), Some(Ran::Cpu));
        assert_eq!(Ran::from_message(SWITCHING_TO_CPU), Some(Ran::Cpu));
        assert_eq!(Ran::from_message("Starting 2x MangaJaNai"), None);
        assert_eq!(tile_in("Upscaling with 2x MangaJaNai (GPU, DirectML) (tile 3 of 12)"), Some((3, 12)));
        assert_eq!(tile_in("Upscaling with X (GPU, DirectML), tile split (tile 7 of 9)"), Some((7, 9)));
        assert_eq!(tile_in("Starting 2x MangaJaNai"), None);
    }

    /// A zip as NuGet's packages are: local headers with extra bytes, then the index and its end record.
    fn zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let (mut out, mut cd) = (vec![], vec![]);
        for (name, data, deflate) in files {
            let packed = if *deflate { miniz_oxide::deflate::compress_to_vec(data, 6) } else { data.to_vec() };
            let (method, crc, at) = (if *deflate { 8u16 } else { 0 }, crc32fast::hash(data), out.len() as u32);
            let sizes = [crc, packed.len() as u32, data.len() as u32];
            out.extend(b"PK\x03\x04");
            out.extend([20u16, 0, method, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
            out.extend(sizes.iter().flat_map(|v| v.to_le_bytes()));
            out.extend([name.len() as u16, 3].iter().flat_map(|v| v.to_le_bytes()));
            out.extend(name.as_bytes());
            out.extend(b"xyz");
            out.extend(&packed);
            cd.extend(b"PK\x01\x02");
            cd.extend([20u16, 20, 0, method, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
            cd.extend(sizes.iter().flat_map(|v| v.to_le_bytes()));
            cd.extend([name.len() as u16, 0, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()));
            cd.extend([0u32, at].iter().flat_map(|v| v.to_le_bytes()));
            cd.extend(name.as_bytes());
        }
        let (n, cd_at) = (files.len() as u16, out.len() as u32);
        out.extend(&cd);
        out.extend(b"PK\x05\x06");
        out.extend([0u16, 0, n, n].iter().flat_map(|v| v.to_le_bytes()));
        out.extend([cd.len() as u32, cd_at].iter().flat_map(|v| v.to_le_bytes()));
        out.extend(0u16.to_le_bytes());
        out
    }

    #[test]
    fn one_file_comes_out_of_a_zip_read_by_ranges() {
        let big: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let dll: Vec<u8> = (0..50_000u32).map(|i| (i % 13) as u8).collect();
        let z = zip(&[("bin/x86-win/DirectML.dll", &big, false), ("bin/x64-win/DirectML.dll", &dll, true), ("readme.txt", b"hola", false)]);
        let mut fetched = 0usize;
        let mut read = |r: Bytes| -> Result<Vec<u8>, String> {
            let (a, n) = match r {
                Bytes::Last(n) => (z.len().saturating_sub(n as usize), n as usize),
                Bytes::At(a, n) => (a as usize, n as usize),
            };
            let b = z.get(a..(a + n).min(z.len())).unwrap_or_default().to_vec();
            fetched += b.len();
            Ok(b)
        };
        assert_eq!(zip_entry(&mut read, "bin/x64-win/DirectML.dll").unwrap(), dll);
        assert_eq!(zip_entry(&mut read, "readme.txt").unwrap(), b"hola");
        assert!(zip_entry(&mut read, "bin/arm-win/DirectML.dll").unwrap_err().contains("no está"));
        assert!(fetched < big.len(), "the other files are not downloaded ({fetched} bytes)");
        // a damaged file is refused
        let mut bad = z.clone();
        let at = bad.windows(4).position(|w| w == b"hola").unwrap();
        bad[at] = b'H';
        let mut read_bad = |r: Bytes| -> Result<Vec<u8>, String> {
            let (a, n) = match r {
                Bytes::Last(n) => (bad.len().saturating_sub(n as usize), n as usize),
                Bytes::At(a, n) => (a as usize, n as usize),
            };
            Ok(bad.get(a..(a + n).min(bad.len())).unwrap_or_default().to_vec())
        };
        assert!(zip_entry(&mut read_bad, "readme.txt").unwrap_err().contains("CRC"));
    }

    /// The real packages (network): `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn the_dlls_come_out_of_nuget() {
        let agent = ureq::AgentBuilder::new().build();
        for (url, inside, name) in onnxruntime_files() {
            let b = zip_entry(&mut |r| http_range(&agent, &url, r), inside).unwrap();
            assert!(b.starts_with(b"MZ") && b.len() > 10_000, "{name}: {} bytes", b.len());
            say!("{name}: {} bytes", b.len());
        }
    }
}
