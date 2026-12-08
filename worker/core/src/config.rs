//! `capikoma.json` in the app's data folder ([`data_dir`]): what Este equipo (Configuración, the tray) sets, read
//! and written whole.
//!
//!   {"server": "https://capichan.com/capikoma", "token": "vw_…", "scope": "studio", "device": "auto", "parallel": 1,
//!    "onlyIdle": false, "autostart": false, "startBackground": false, "closeToTray": true}
//!
//! `capishot` (Capishot's command line, default the one installed with the app) and `models` (where Manga LaMa's
//! weights come from) are kept for scripts. Keys it doesn't know are kept as they are.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const FILE: &str = "capikoma.json";
pub const DEFAULT_SERVER: &str = "https://capichan.com/capikoma";
const DEFAULT_MODELS: &str = "https://r2.capichan.com/capishot/models/";

/// Where the image AI runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// DirectML when its DLLs are here (Windows), else the GPU through wgpu, else the processor.
    #[default]
    Auto,
    /// DirectML only: a page it fails on is an error, not a run on wgpu.
    Directml,
    /// The GPU through wgpu (DirectX 12 / Vulkan), never DirectML.
    Wgpu,
    /// The processor: the same result, much slower.
    Cpu,
}

impl Device {
    pub const ALL: [Device; 4] = [Device::Auto, Device::Directml, Device::Wgpu, Device::Cpu];

    pub fn label(self) -> &'static str {
        match self {
            Device::Auto => "Automático",
            Device::Directml => "DirectML",
            Device::Wgpu => "GPU sin DirectML (wgpu)",
            Device::Cpu => "CPU",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Device::Auto => "DirectML si se puede, si no la GPU por wgpu, si no la CPU",
            Device::Directml => "Solo DirectML (lo más rápido en Windows)",
            Device::Wgpu => "La GPU por DirectX 12 o Vulkan, sin DirectML",
            Device::Cpu => "El procesador: el mismo resultado, mucho más lento",
        }
    }
}

/// Whose GPU tasks this PC takes («Toma trabajo de»).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// Todo Capikoma: any scan's pages, and works of none (the server's `scope=all`).
    All,
    /// Scans de Capibara: any scan's pages (`scope=capibara`).
    Capibara,
    /// Mi scan o grupo: the works of its person's scans (`scope=scan`; an install from before the modes said `studio`).
    #[default]
    #[serde(alias = "studio")]
    Scan,
    /// Only what this person started or has open (`scope=mine`, by the token's account).
    Mine,
    /// None: the app is only the person's own AI.
    Off,
}

impl Scope {
    pub const ALL: [Scope; 5] = [Scope::All, Scope::Capibara, Scope::Scan, Scope::Mine, Scope::Off];

    pub fn label(self) -> &'static str {
        match self {
            Scope::All => "Todo Capikoma",
            Scope::Capibara => "Scans de Capibara",
            Scope::Scan => "Mi scan o grupo",
            Scope::Mine => "Solo yo",
            Scope::Off => "Apagado",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Scope::All => "all",
            Scope::Capibara => "capibara",
            Scope::Scan => "scan",
            Scope::Mine => "mine",
            Scope::Off => "off",
        }
    }

    pub fn from_key(k: &str) -> Option<Scope> {
        Scope::ALL.into_iter().find(|s| s.key() == k)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    pub server: String,
    pub token: String,
    pub scope: Scope,
    pub device: Device,
    /// Capishot sessions working one task's fragments at once (1 to 4: on one GPU two sessions compete for it).
    pub parallel: usize,
    /// Asks for work only while nobody uses the PC (no mouse or keyboard for [`IDLE_MINUTES`]).
    pub only_idle: bool,
    pub autostart: bool,
    /// Started with Windows: in the background (the tray), without the window.
    pub start_background: bool,
    /// Closing the window leaves the app in the background (the tray) instead of quitting.
    pub close_to_tray: bool,
    /// The note "sigue en segundo plano" was shown (the first time the window is closed).
    pub told_tray: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub capishot: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub models: String,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Minutes without mouse or keyboard before the PC counts as idle.
pub const IDLE_MINUTES: u64 = 5;

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            server: DEFAULT_SERVER.into(),
            token: String::new(),
            scope: Scope::Scan,
            device: Device::Auto,
            parallel: 1,
            only_idle: false,
            autostart: false,
            start_background: false,
            close_to_tray: true,
            told_tray: false,
            capishot: String::new(),
            models: String::new(),
            other: Map::new(),
        }
    }
}

impl Settings {
    /// The settings in `dir` (defaults when there are none) and what went wrong reading them, said once.
    pub fn load(dir: &Path) -> (Settings, Vec<String>) {
        let path = dir.join(FILE);
        let mut notes = vec![];
        let v: Value = match std::fs::read_to_string(&path) {
            Ok(t) => serde_json::from_str(&t).unwrap_or_else(|e| {
                notes.push(format!("{FILE} no se pudo leer ({e}): empiezo con los ajustes por defecto"));
                json!({})
            }),
            Err(_) => json!({}),
        };
        let mut s: Settings = serde_json::from_value(v).unwrap_or_else(|e| {
            notes.push(format!("{FILE} tiene un valor raro ({e}): empiezo con los ajustes por defecto"));
            Settings::default()
        });
        s.tidy();
        (s, notes)
    }

    /// Written whole (a temporary file renamed over the old one: never half a file).
    pub fn save(&self, dir: &Path) -> Result<(), String> {
        let path = dir.join(FILE);
        let _ = std::fs::create_dir_all(dir);
        let part = dir.join(format!("{FILE}.part"));
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&part, text).and_then(|_| std::fs::rename(&part, &path)).map_err(|e| format!("no pude guardar {}: {e}", path.display()))
    }

    /// Values within range, the address without its last slash and the token without spaces.
    pub fn tidy(&mut self) {
        self.server = self.server.trim().trim_end_matches('/').to_string();
        if self.server.is_empty() {
            self.server = DEFAULT_SERVER.into();
        }
        self.token = self.token.trim().to_string();
        self.parallel = self.parallel.clamp(1, 4);
    }

    /// What is missing before asking for work, said for the window.
    pub fn problem(&self) -> Option<String> {
        if !(self.server.starts_with("https://") || self.server.starts_with("http://")) {
            return Some("La dirección del servidor debe empezar con https://".into());
        }
        if self.token.is_empty() {
            return Some("Falta el token: inicia sesión en Capikoma en esta ventana (lo crea solo)".into());
        }
        if !self.token.starts_with("vw_") {
            return Some("El token debe empezar con vw_".into());
        }
        None
    }

    pub fn models_url(&self) -> &str {
        if self.models.is_empty() { DEFAULT_MODELS } else { &self.models }
    }

    /// Whether a change needs the work to start again (a new server, token, scope, device or number of sessions); the
    /// rest applies as it is.
    pub fn restarts_work(&self, old: &Settings) -> bool {
        (&self.server, &self.token, self.scope, self.device, self.parallel, &self.capishot, &self.models) != (&old.server, &old.token, old.scope, old.device, old.parallel, &old.capishot, &old.models)
    }

    /// The server's address as the window says it: "capichan.com/capikoma".
    pub fn server_short(&self) -> &str {
        self.server.trim_start_matches("https://").trim_start_matches("http://")
    }
}

/// The folder of the program (Capishot's command line is installed beside it).
pub fn program_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."))
}

/// Where the app keeps its settings, log, models, DirectML's DLLs and work files: `%LOCALAPPDATA%\Capikoma` (an
/// update replaces the program's folder, never this), `~/.local/share/capikoma` elsewhere; `CAPIKOMA_DATA` for tests.
pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("CAPIKOMA_DATA") {
        return PathBuf::from(d);
    }
    let base = if cfg!(windows) { std::env::var_os("LOCALAPPDATA").map(PathBuf::from) } else { std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share"))) };
    base.map(|b| b.join(if cfg!(windows) { "Capikoma" } else { "capikoma" })).unwrap_or_else(program_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capikoma-cfg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn no_file_is_the_defaults_and_nothing_is_written() {
        let d = dir("none");
        let (s, notes) = Settings::load(&d);
        assert_eq!(s, Settings::default());
        assert!(notes.is_empty());
        assert!(!d.join(FILE).exists());
        assert!(s.problem().unwrap().contains("Falta el token"));
    }

    #[test]
    fn settings_saved_come_back_the_same_with_unknown_keys_kept() {
        let d = dir("roundtrip");
        std::fs::write(d.join(FILE), r#"{"server": "https://x.test/capikoma/", "token": " vw_abc ", "parallel": 9, "extra": {"a": 1}}"#).unwrap();
        let (mut s, notes) = Settings::load(&d);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!((s.server.as_str(), s.token.as_str(), s.parallel), ("https://x.test/capikoma", "vw_abc", 4));
        assert_eq!(s.server_short(), "x.test/capikoma");
        assert_eq!(s.problem(), None);
        s.device = Device::Cpu;
        s.only_idle = true;
        s.start_background = true;
        s.scope = Scope::Mine;
        s.save(&d).unwrap();
        let text = std::fs::read_to_string(d.join(FILE)).unwrap();
        assert!(text.contains("\"onlyIdle\": true") && text.contains("\"device\": \"cpu\"") && text.contains("\"scope\": \"mine\"") && text.contains("\"extra\""), "{text}");
        assert!(!text.contains("capishot"), "empty paths are not written");
        assert!(!d.join(format!("{FILE}.part")).exists());
        assert_eq!(Settings::load(&d).0, s);
    }

    #[test]
    fn an_install_from_before_the_modes_takes_from_its_scan() {
        let d = dir("studio");
        std::fs::write(d.join(FILE), r#"{"server": "https://x.test/capikoma", "token": "vw_abc", "scope": "studio"}"#).unwrap();
        let (s, notes) = Settings::load(&d);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(s.scope, Scope::Scan);
        assert_eq!(Settings::default().scope, Scope::Scan, "the default");
        for k in ["all", "capibara", "scan", "mine", "off"] {
            assert_eq!(Scope::from_key(k).unwrap().key(), k);
        }
    }

    #[test]
    fn a_broken_file_is_said_and_not_overwritten() {
        let d = dir("broken");
        std::fs::write(d.join(FILE), "{nope").unwrap();
        let (s, notes) = Settings::load(&d);
        assert_eq!(s, Settings::default());
        assert!(notes[0].contains("no se pudo leer"));
        assert_eq!(std::fs::read_to_string(d.join(FILE)).unwrap(), "{nope");
        std::fs::write(d.join(FILE), r#"{"device": "quantum"}"#).unwrap();
        assert!(Settings::load(&d).1[0].contains("valor raro"));
    }

    #[test]
    fn only_some_changes_restart_the_work() {
        let a = Settings { token: "vw_1".into(), ..Settings::default() };
        assert!(!Settings { only_idle: true, autostart: true, start_background: true, close_to_tray: false, ..a.clone() }.restarts_work(&a));
        assert!(Settings { scope: Scope::Mine, ..a.clone() }.restarts_work(&a));
        assert!(Settings { device: Device::Cpu, ..a.clone() }.restarts_work(&a));
        assert!(Settings { token: "vw_2".into(), ..a.clone() }.restarts_work(&a));
        assert!(Settings { server: "http://x".into(), token: "nope".into(), ..a }.problem().unwrap().contains("vw_"));
    }
}
