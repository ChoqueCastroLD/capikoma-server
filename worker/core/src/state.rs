//! What the work tells Este equipo and the tray (and what they ask of it): one shared state, its log and
//! today's numbers. The log also goes to `capikoma.log` next to the settings (moved to `.log.1` at 2 MB) and, with
//! `--headless`, to the console.

use crate::config::Settings;
use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

/// Lines the window keeps.
const LOG_LINES: usize = 200;
const LOG_ROTATE: u64 = 2 << 20;

/// What the work is doing.
#[derive(Clone, Debug, PartialEq)]
pub enum Conn {
    Starting(String),
    /// The settings lack something (said).
    Setup(String),
    Waiting,
    /// `stage`: what the server hears (gpu::Progress). `device`: where it runs, once known.
    Working { what: String, p: String, pg: String, done: usize, total: usize, detail: String, stage: &'static str, device: String },
    Offline { error: String, retry_at: Instant },
    Paused,
    /// Only while idle, and the PC is in use.
    NotIdle,
    /// The scope is Apagado: it takes no one's tasks (the person's own AI still runs here).
    Off,
    /// The person's own AI is running here: the studio's tasks wait for it.
    Yielding,
    /// The app around the work is busy with something of its own (uploading pages): the studio's tasks wait.
    Held,
    /// It can't work (no GPU, Capishot didn't open): said, waiting for other settings.
    Stopped(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Today {
    pub day: u32,
    pub fragments: u64,
    pub upscales: u64,
    pub gpu_secs: f64,
}

#[derive(Clone, Debug)]
pub struct Status {
    pub conn: Conn,
    /// Where Manga LaMa ran last, as Capishot's reply names it ("NVIDIA GeForce RTX 3060 Ti (DirectML)").
    pub device: String,
    /// The same as a tag: `directml` | `wgpu` | `cpu` (the reply's `cpu`, not a guess from the name).
    pub lama: &'static str,
    /// Where the upscale runs ("DirectML (ONNX Runtime 1.24.4)", "wgpu").
    pub upscale_on: String,
    pub last_fragment: Option<(f64, &'static str)>,
    pub last_upscale: Option<(f64, String)>,
    pub today: Today,
    /// The last task failed or the server is out of reach.
    pub error: bool,
    /// The tasks this PC ended since it started, the newest last (Trabajos' Esta PC).
    pub did: VecDeque<Did>,
}

/// A task this PC ended: what, where, when and how.
#[derive(Clone, Debug, PartialEq)]
pub struct Did {
    /// `upscale` or `redraw`.
    pub kind: String,
    pub p: String,
    pub ch: String,
    pub pg: String,
    /// When it ended (ms since 1970).
    pub at: u64,
    pub secs: f64,
    /// Why it failed (cancelled is no failure).
    pub error: Option<String>,
    pub cancelled: bool,
}

/// The ended tasks kept for Esta PC.
pub const DID_KEPT: usize = 30;

impl Status {
    /// Whether a task is under way (an update waits for it to end).
    pub fn busy(&self) -> bool {
        matches!(self.conn, Conn::Working { .. })
    }

    /// What the work is doing, in one line (the tray, Este equipo).
    pub fn line(&self) -> String {
        let page = |pg: &str| if pg.chars().next().is_some_and(|c| c.is_ascii_digit()) { format!("p{pg}") } else { pg.to_string() };
        match &self.conn {
            Conn::Starting(what) => format!("{what}…"),
            Conn::Setup(e) => e.clone(),
            Conn::Waiting => "Esperando trabajo".into(),
            Conn::Working { what, p, pg, detail, .. } if what == "Upscale" => {
                format!("Upscale de {p} {}{}", page(pg), if detail.is_empty() { String::new() } else { format!(", {detail}") })
            }
            Conn::Working { p, pg, done, total, .. } => format!("Trabajando en {p} {}, {done} de {total} fragmento{}", page(pg), if *total == 1 { "" } else { "s" }),
            Conn::Offline { retry_at, .. } => format!("Sin conexión, reintento en {} s", retry_at.saturating_duration_since(Instant::now()).as_secs()),
            Conn::Paused => "En pausa".into(),
            Conn::NotIdle => format!("Esperando a que la PC quede inactiva ({} min sin uso)", crate::config::IDLE_MINUTES),
            Conn::Off => "Worker apagado".into(),
            Conn::Yielding => "Esperando: tu IA va primero".into(),
            Conn::Held => "Esperando: Capikoma está ocupado en este equipo".into(),
            Conn::Stopped(e) => stopped_es(e),
        }
    }
}

/// Why the work stopped, for a person: the cases with something to do about them, the rest a line that points at the
/// log (it holds the words as they came).
fn stopped_es(e: &str) -> String {
    if e.starts_with(crate::work::NO_GPU) {
        format!("Detenido: {e}")
    } else if e.starts_with("token inválido") {
        "Detenido: el token de este equipo ya no sirve. Vuelve a entrar en Capikoma.".into()
    } else if e.starts_with("no pude abrir") {
        "Detenido: Capishot no se pudo abrir. Reinstala Capikoma.".into()
    } else {
        "Detenido por un error. Los detalles están en capikoma.log.".into()
    }
}

/// Whether the work may ask for a task now, else what it says meanwhile (nothing is taken): paused, Apagado, the
/// person's own AI running here, the app busy, or the PC in use with "solo cuando la PC está inactiva". In that order:
/// what the person chose is said before what waits on its own.
pub fn gate(paused: bool, scope: crate::config::Scope, own_ai: bool, app_busy: bool, in_use: bool) -> Option<Conn> {
    if paused {
        Some(Conn::Paused)
    } else if scope == crate::config::Scope::Off {
        Some(Conn::Off)
    } else if own_ai {
        Some(Conn::Yielding)
    } else if app_busy {
        Some(Conn::Held)
    } else if in_use {
        Some(Conn::NotIdle)
    } else {
        None
    }
}

static HELD: AtomicUsize = AtomicUsize::new(0);
static OWN_AI: AtomicUsize = AtomicUsize::new(0);

/// While kept, the work takes no new task (the app uploading pages, its own heavy work); the task under way ends.
#[must_use]
pub struct Hold(&'static AtomicUsize);

/// The work held until the [`Hold`] is dropped (several holds add up).
pub fn hold() -> Hold {
    HELD.fetch_add(1, Ordering::SeqCst);
    Hold(&HELD)
}

/// The work held for the person's own AI in the app (the editor's Quitar con IA on this GPU): no new task, and one
/// that came in while asking waits until it ends (a removal takes seconds), so the two never share the GPU.
pub fn hold_for_own_ai() -> Hold {
    OWN_AI.fetch_add(1, Ordering::SeqCst);
    Hold(&OWN_AI)
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Some hold is kept.
pub fn held() -> bool {
    HELD.load(Ordering::SeqCst) > 0
}

/// The person's own AI runs in the app.
pub fn own_ai() -> bool {
    OWN_AI.load(Ordering::SeqCst) > 0
}

static APP: OnceLock<(&'static str, &'static str)> = OnceLock::new();

/// The program the work runs in, as the log and the server hear it: ("Capikoma", "3.4.0"). The app's name
/// by default.
pub fn set_app(name: &'static str, version: &'static str) {
    let _ = APP.set((name, version));
}

pub fn app() -> (&'static str, &'static str) {
    APP.get().copied().unwrap_or(("Capikoma", env!("CARGO_PKG_VERSION")))
}

/// What the window asks of the work.
#[derive(Clone, Debug)]
pub struct Control {
    pub paused: bool,
    /// The settings in force; `generation` goes up when a change needs the work to start again.
    pub settings: Settings,
    pub generation: u64,
}

pub struct Shared {
    pub status: Mutex<Status>,
    pub control: Mutex<Control>,
    log: Mutex<Log>,
    /// Called on each change (the tray and the web hear of it).
    repaint: Mutex<Option<Box<dyn Fn() + Send>>>,
}

struct Log {
    lines: VecDeque<String>,
    file: Option<PathBuf>,
    console: bool,
}

static SHARED: OnceLock<Shared> = OnceLock::new();

/// The state, set up once by [`init`].
pub fn get() -> &'static Shared {
    SHARED.get().expect("state::init first")
}

/// `log_file`: where the log is kept; `console`: also printed (`--headless`).
pub fn init(settings: Settings, log_file: Option<PathBuf>, console: bool) -> &'static Shared {
    SHARED.get_or_init(|| Shared {
        status: Mutex::new(Status {
            conn: Conn::Starting("Abriendo".into()),
            device: String::new(),
            lama: "",
            upscale_on: String::new(),
            last_fragment: None,
            last_upscale: None,
            today: Today { day: crate::sys::today(), ..Today::default() },
            error: false,
            did: VecDeque::new(),
        }),
        control: Mutex::new(Control { paused: false, settings, generation: 0 }),
        log: Mutex::new(Log { lines: VecDeque::new(), file: log_file, console }),
        repaint: Mutex::new(None),
    })
}

impl Shared {
    pub fn status(&self) -> MutexGuard<'_, Status> {
        self.status.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn control(&self) -> MutexGuard<'_, Control> {
        self.control.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A change to the status, then the window drawn again.
    pub fn update(&self, f: impl FnOnce(&mut Status)) {
        f(&mut self.status());
        self.poke();
    }

    pub fn set_conn(&self, c: Conn) {
        self.update(|s| s.conn = c);
    }

    pub fn on_repaint(&self, f: Box<dyn Fn() + Send>) {
        *self.repaint.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
    }

    pub fn poke(&self) {
        if let Some(f) = self.repaint.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            f();
        }
    }

    /// Today's numbers, started again on a new day.
    pub fn count(&self, fragments: u64, upscales: u64, gpu_secs: f64) {
        self.update(|s| {
            let day = crate::sys::today();
            if s.today.day != day {
                s.today = Today { day, ..Today::default() };
            }
            s.today.fragments += fragments;
            s.today.upscales += upscales;
            s.today.gpu_secs += gpu_secs;
        });
    }

    pub fn line(&self, error: bool, text: &str) {
        let stamped = format!("{} {text}", crate::sys::clock());
        {
            let mut log = self.log.lock().unwrap_or_else(|e| e.into_inner());
            if log.console {
                if error { eprintln!("{text}") } else { println!("{text}") }
            }
            if let Some(path) = log.file.clone() {
                if std::fs::metadata(&path).is_ok_and(|m| m.len() > LOG_ROTATE) {
                    let _ = std::fs::rename(&path, path.with_extension("log.1"));
                }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    let _ = writeln!(f, "{stamped}");
                }
            }
            log.lines.push_back(stamped);
            while log.lines.len() > LOG_LINES {
                log.lines.pop_front();
            }
        }
        self.poke();
    }

    pub fn log_text(&self) -> String {
        let log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        log.lines.iter().map(String::as_str).collect::<Vec<_>>().join("\n")
    }
}

/// A GPU task ended, for whoever listens (the app's usage data).
pub struct TaskEnd<'a> {
    pub kind: &'a str,
    pub secs: f64,
    /// Where it ran, as the log says it.
    pub device: &'a str,
    pub error: Option<&'a str>,
    /// Stopped because nobody wants it any more: neither done nor failed.
    pub cancelled: bool,
    /// The picture it made (an upscale's).
    pub size: (u32, u32),
    /// Its fragments (Manga LaMa's).
    pub items: usize,
    /// An upscale's: its model, scale, tiles, and whether the GPU's first choice failed and another finished it.
    pub note: TaskNote,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TaskNote {
    pub model: String,
    pub scale: u64,
    pub tiles: u64,
    pub fell_back: bool,
    /// Where it ran or was running, also when it failed.
    pub device: String,
}

static ON_TASK: OnceLock<Box<dyn Fn(TaskEnd) + Send + Sync>> = OnceLock::new();
static TASK_SIZE: (AtomicU32, AtomicU32) = (AtomicU32::new(0), AtomicU32::new(0));
static TASK_NOTE: Mutex<Option<TaskNote>> = Mutex::new(None);

/// `f` hears of every task that ends (set once).
pub fn on_task(f: impl Fn(TaskEnd) + Send + Sync + 'static) {
    let _ = ON_TASK.set(Box::new(f));
}

/// The task under way made this PNG (its size is read from its header).
pub fn task_png(png: &[u8]) {
    if let (Some(w), Some(h)) = (png.get(16..20), png.get(20..24)) {
        TASK_SIZE.0.store(u32::from_be_bytes([w[0], w[1], w[2], w[3]]), Ordering::Relaxed);
        TASK_SIZE.1.store(u32::from_be_bytes([h[0], h[1], h[2], h[3]]), Ordering::Relaxed);
    }
}

/// What the task under way has found out about itself so far.
pub fn task_note(f: impl FnOnce(&mut TaskNote)) {
    f(TASK_NOTE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(TaskNote::default));
}

pub fn task_ended(task: &serde_json::Value, secs: f64, device: &str, error: Option<&str>, cancelled: bool) {
    let size = (TASK_SIZE.0.swap(0, Ordering::Relaxed), TASK_SIZE.1.swap(0, Ordering::Relaxed));
    let note = TASK_NOTE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    if let Some(sh) = SHARED.get() {
        let s = |k: &str| task[k].as_str().unwrap_or_default().to_string();
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        let did = Did { kind: s("kind"), p: s("p"), ch: s("ch"), pg: s("pg"), at, secs, error: error.filter(|_| !cancelled).map(str::to_string), cancelled };
        sh.update(|st| {
            st.did.push_back(did);
            while st.did.len() > DID_KEPT {
                st.did.pop_front();
            }
        });
    }
    if let Some(f) = ON_TASK.get() {
        let device = if device.is_empty() { note.device.as_str() } else { device };
        f(TaskEnd { kind: task["kind"].as_str().unwrap_or_default(), secs, device, error, cancelled, size, items: task["items"].as_array().map_or(0, Vec::len), note: note.clone() });
    }
}

/// A line of the log (the console's println before the window).
#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { $crate::state::get().line(false, &format!($($t)*)) };
}

/// A line of the log that is a problem.
#[macro_export]
macro_rules! warn {
    ($($t:tt)*) => { $crate::state::get().line(true, &format!($($t)*)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_keeps_its_last_lines_and_the_numbers_add_up() {
        let s = init(Settings::default(), None, false);
        for i in 0..LOG_LINES + 5 {
            s.line(false, &format!("línea {i}"));
        }
        let text = s.log_text();
        assert_eq!(text.lines().count(), LOG_LINES);
        assert!(text.lines().next().unwrap().ends_with("línea 5") && text.ends_with(&format!("línea {}", LOG_LINES + 4)));
        s.count(3, 0, 1.5);
        s.count(0, 1, 2.0);
        let t = s.status().today.clone();
        assert_eq!((t.fragments, t.upscales, t.gpu_secs), (3, 1, 3.5));
        s.set_conn(Conn::Working { what: "Manga LaMa".into(), p: "Hiyoku".into(), pg: "027".into(), done: 1, total: 3, detail: String::new(), stage: "redraw", device: String::new() });
        assert_eq!(s.status().line(), "Trabajando en Hiyoku p027, 1 de 3 fragmentos");
        assert!(s.status().busy());
        for i in 0..DID_KEPT + 2 {
            task_ended(&serde_json::json!({"kind": "redraw", "p": "obra", "ch": "c1", "pg": format!("{i:03}")}), 1.0, "", (i == 0).then_some("falló"), false);
        }
        let did = s.status().did.clone();
        assert_eq!(did.len(), DID_KEPT, "the newest kept");
        assert_eq!((did[0].pg.as_str(), did.back().unwrap().pg.as_str()), ("002", "031"));
        task_ended(&serde_json::json!({"kind": "upscale", "p": "obra", "ch": "c1", "pg": "040"}), 1.0, "", Some("cancelada"), true);
        let last = s.status().did.back().cloned().unwrap();
        assert!(last.cancelled && last.error.is_none() && last.at > 0);
        s.set_conn(Conn::Paused);
        assert_eq!(s.status().line(), "En pausa");
        assert_eq!(stopped_es("Capishot se cerró: broken pipe"), "Detenido por un error. Los detalles están en capikoma.log.");
        assert!(stopped_es("token inválido o revocado: vuelve a entrar en Capikoma").contains("ya no sirve"));
    }

    #[test]
    fn the_gate_says_why_no_task_is_taken() {
        use crate::config::Scope::*;
        assert_eq!(gate(false, Scan, false, false, false), None);
        assert_eq!(gate(false, Mine, false, false, false), None);
        assert_eq!(gate(false, Off, false, false, false), Some(Conn::Off));
        assert_eq!(gate(true, Scan, true, true, true), Some(Conn::Paused), "a pause is said first");
        assert_eq!(gate(true, Off, false, false, false), Some(Conn::Paused));
        assert_eq!(gate(false, Scan, true, true, false), Some(Conn::Yielding), "the person's AI goes first");
        assert_eq!(gate(false, Mine, false, true, true), Some(Conn::Held));
        assert_eq!(gate(false, Scan, false, false, true), Some(Conn::NotIdle));
    }

    #[test]
    fn holds_add_up_and_end_with_their_guards() {
        assert!(!held());
        let a = hold();
        let b = hold();
        drop(a);
        assert!(held());
        drop(b);
        assert!(!held());
        let ai = hold_for_own_ai();
        assert!(own_ai() && !held(), "the AI's hold is its own");
        drop(ai);
        assert!(!own_ai());
    }
}
