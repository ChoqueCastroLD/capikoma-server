//! `capikoma.toml`: where the library lives, which pipeline tools to run and how the AI is driven.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Address the web server listens on. Keep it on 127.0.0.1 unless `password` is set.
    pub bind: String,
    /// Library root: every sub-folder holding a `raw/` folder is a project.
    pub root: PathBuf,
    /// When set, the browser has to log in with it. `CAPIKOMA_PASSWORD` wins when set.
    pub password: String,
    /// URL prefix the app is served below (`/capikoma` unless set; empty = at the root of the domain).
    pub base_path: String,
    /// Typeset languages shown and produced by default.
    pub langs: Vec<String>,
    /// Fonts the typesetter may use (served to the browser for the live preview).
    pub fonts_dir: PathBuf,
    pub tools: Tools,
    pub ai: Ai,
    pub translate: Translate,
    /// Per-project overrides, keyed by folder name.
    pub projects: BTreeMap<String, ProjectCfg>,
    /// Capikoma's own paid AI (its readings, translations, checks and reviews, the page's chat): off unless turned on
    /// here or with `CAPIKOMA_PAID_AI=1`. Off, the free tools stay (manual work, outside agents, image AI on the GPU).
    pub paid_ai: bool,
    /// The native app's release manifest the landing reads its download from (`CAPIKOMA_RELEASE_MANIFEST` wins).
    pub release_manifest: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Tools {
    pub python: PathBuf,
    /// Working directory of every tool; relative script paths resolve from here.
    pub cwd: PathBuf,
    pub clean: PathBuf,
    pub upscale: PathBuf,
    pub typeset: PathBuf,
    pub edgecheck: PathBuf,
    pub edgecut: PathBuf,
    pub autobox: PathBuf,
    /// The page PSD tool (pipeline/psd/page.py): every job step runs it.
    pub page: PathBuf,
    /// `gpu` or `cpu` for LaMa (clean) and MangaJaNai (upscale).
    pub device: String,
    /// Tool documentation handed to the AI as its reference (mask methods, typeset JSON keys, house rules).
    pub skills: Vec<PathBuf>,
    /// Folders of house helper scripts the AI may run (bubgeo.py, rawink.py, cmp.py, ...).
    pub helpers: Vec<PathBuf>,
    /// PSD -> PNG command for hand-edited PSDs. `{psd}`/`{png}` are Windows paths, `{psd_wsl}`/`{png_wsl}` WSL ones.
    pub compile: Vec<String>,
    /// Seconds before a tool run is killed.
    pub timeout: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Ai {
    /// File holding the Anthropic API key (one line). `ANTHROPIC_API_KEY` wins when set.
    pub key_file: PathBuf,
    /// File holding the workspace id, for keys not scoped to a workspace (sent as `anthropic-workspace-id`).
    /// `ANTHROPIC_WORKSPACE_ID` wins when set; a missing file means no header.
    pub workspace_file: PathBuf,
    pub model: String,
    /// `low` | `medium` | `high` | `xhigh` | `max`.
    pub effort: String,
    pub max_turns: u32,
    /// A run stops once it has spent this much (USD, API prices).
    pub budget_usd: f64,
    /// Server-side refusal fallbacks (beta).
    pub fallbacks: bool,
    pub max_image_px: u32,
    /// USD per million tokens: input, output, cache read, cache write.
    pub prices: BTreeMap<String, [f64; 4]>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Translate {
    /// `claude` (the page agent translates) or `deepseek` (cheap drafts the agent then reviews).
    pub provider: String,
    pub deepseek_key_file: PathBuf,
    pub deepseek_url: String,
    pub deepseek_model: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ProjectCfg {
    pub langs: Option<Vec<String>>,
    /// Language of the lettering in the raw (what the cleaner removes).
    pub source_lang: Option<String>,
    /// Language the others are translated from (the house translation).
    pub base_lang: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7878".into(),
            root: ".".into(),
            password: String::new(),
            base_path: "/capikoma".into(),
            langs: vec!["es".into(), "en".into(), "pt".into()],
            fonts_dir: "fuentes".into(),
            tools: Tools::default(),
            ai: Ai::default(),
            translate: Translate::default(),
            projects: BTreeMap::new(),
            paid_ai: false,
            release_manifest: "https://r2.capichan.com/capikoma/native/latest.json".into(),
        }
    }
}

impl Default for Tools {
    fn default() -> Self {
        Self {
            python: "python".into(),
            cwd: ".".into(),
            clean: ".claude/skills/manga-clean/scripts/pg.py".into(),
            upscale: ".claude/skills/manga-clean/scripts/upscale.py".into(),
            typeset: ".claude/skills/manga-type/scripts/typeset.py".into(),
            edgecheck: ".claude/skills/manga-type/scripts/edgecheck.py".into(),
            edgecut: ".claude/skills/manga-type/scripts/edgecut.py".into(),
            autobox: ".claude/skills/manga-type/scripts/autobox.py".into(),
            page: "psd/page.py".into(),
            device: "gpu".into(),
            skills: vec![
                ".claude/skills/manga-clean/SKILL.md".into(),
                ".claude/skills/manga-type/SKILL.md".into(),
            ],
            helpers: vec![".claude/skills/manga-clean/scripts".into(), ".claude/skills/manga-type/scripts".into()],
            compile: [
                "wsl.exe",
                "-d",
                "Ubuntu",
                "--",
                "bash",
                "-c",
                "XDG_DATA_HOME=$HOME/xdg exec /mnt/d/mangas/capishot/target-linux/capishot-cli compile '{psd_wsl}' --out '{png_wsl}' --fonts $HOME/xdg/fonts",
            ]
            .map(String::from)
            .to_vec(),
            timeout: 1800,
        }
    }
}

impl Default for Ai {
    fn default() -> Self {
        let mut prices = BTreeMap::new();
        prices.insert("claude-opus-5-5".into(), [4.0, 20.0, 0.20, 5.0]);
        prices.insert("claude-sonnet-5-5".into(), [2.0, 10.0, 0.20, 2.5]);
        prices.insert("claude-haiku-5-5".into(), [0.10, 0.50, 0.01, 0.125]);
        prices.insert("claude-fable-5-1".into(), [10.0, 50.0, 0.25, 12.5]);
        Self {
            key_file: ".anthropic_key".into(),
            workspace_file: ".anthropic_workspace".into(),
            model: "claude-opus-5-5".into(),
            effort: "medium".into(),
            max_turns: 40,
            budget_usd: 2.0,
            fallbacks: true,
            max_image_px: 1568,
            prices,
        }
    }
}

impl Default for Translate {
    fn default() -> Self {
        Self {
            provider: "claude".into(),
            deepseek_key_file: ".deepseek_key".into(),
            deepseek_url: "https://api.deepseek.com/chat/completions".into(),
            deepseek_model: "deepseek-chat".into(),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let mut cfg: Config = if path.exists() {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?
        } else {
            tracing::warn!("{} not found, using defaults", path.display());
            Config::default()
        };
        // Deployment overrides (containers set these in the environment / .env).
        let env = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        if let Some(v) = env("CAPIKOMA_PASSWORD") {
            cfg.password = v;
        }
        if let Some(v) = env("CAPIKOMA_BIND") {
            cfg.bind = v;
        }
        if let Some(v) = env("CAPIKOMA_ROOT") {
            cfg.root = v.into();
        }
        if let Some(v) = env("CAPIKOMA_PAID_AI") {
            cfg.paid_ai = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
        }
        if let Some(v) = env("CAPIKOMA_RELEASE_MANIFEST") {
            cfg.release_manifest = v;
        }
        if let Some(v) = env("CAPIKOMA_BASE_PATH") {
            cfg.base_path = v;
        }
        cfg.base_path = cfg.base_path.trim_end_matches('/').to_string();
        if !cfg.base_path.is_empty() && !cfg.base_path.starts_with('/') {
            cfg.base_path.insert(0, '/');
        }
        // Relative paths in the config are relative to the library root.
        let root = cfg.root.clone();
        let under = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = root.join(&*p)
            }
        };
        under(&mut cfg.fonts_dir);
        under(&mut cfg.tools.cwd);
        under(&mut cfg.ai.key_file);
        under(&mut cfg.ai.workspace_file);
        under(&mut cfg.translate.deepseek_key_file);
        Ok(cfg)
    }

    pub fn project(&self, name: &str) -> ProjectCfg {
        self.projects.get(name).cloned().unwrap_or_default()
    }

    pub fn tool(&self, p: &Path) -> PathBuf {
        if p.is_relative() { self.tools.cwd.join(p) } else { p.to_path_buf() }
    }

    /// Optimizar (pipeline/upload/optimize.py): beside page.py's folder, the pipeline's.
    pub fn optimizer(&self) -> PathBuf {
        let page = self.tool(&self.tools.page);
        page.parent().and_then(Path::parent).unwrap_or(&self.tools.cwd).join("upload").join("optimize.py")
    }

    pub fn state_dir(&self) -> PathBuf {
        self.root.join(".capikoma")
    }

    pub fn price(&self, model: &str) -> [f64; 4] {
        self.ai.prices.get(model).copied().unwrap_or([4.0, 20.0, 0.20, 5.0])
    }
}

/// Reads a one-line secret file without ever logging it.
pub fn read_secret(env: &str, file: &Path) -> Option<String> {
    if let Ok(v) = std::env::var(env) {
        if !v.trim().is_empty() {
            return Some(v.trim().to_string());
        }
    }
    std::fs::read_to_string(file).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}
