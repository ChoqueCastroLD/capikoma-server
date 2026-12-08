//! The library on disk. Nothing here is a database: projects, chapters and pages are read from the folders
//! the pipeline tools already use, and every stage's state comes from file modification times.
//!
//! One PSD per page holds all the work (docs/psd-unico.md); the renders are derived from it.
//!
//! ```text
//! <root>/<project>/raw/<chapter>/<page>.jpg|png|webp     source page (never touched)
//! <root>/<project>/pages/<chapter>/<page>.psd            the page: base/raw, clean, lang_es, lang_en, lang_pt
//! <root>/<project>/rules.yaml                            the work's rules and glossary (the only thing outside the PSDs)
//! <root>/<project>/.capikoma/                             app state and caches, all derived or disposable:
//!     render/<view>/<chapter>/<page>.png                 views of the PSD (raw = base, clean, es, en, pt)
//!     cache/layers/<chapter>/<page>.json                 the PSD's layer tree, rebuilt on every save
//!     history/<chapter>/<page>/psd@<ms>@<by>.psd          previous versions of the PSD
//!     notes.json, review.json, publish/<lang>/<chapter>/  notes, approvals, upload sheets
//! ```

use crate::config::Config;
use anyhow::{bail, Result};
use serde::Serialize;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const IMAGE_EXTS: [&str; 4] = ["jpg", "jpeg", "png", "webp"];
const SKIP_PAGES: [&str; 1] = ["credits"];

#[derive(Debug, Clone, Serialize)]
pub struct Project {
    pub id: String,
    pub langs: Vec<String>,
    pub scale: u32,
    pub source_lang: String,
    pub base_lang: String,
    pub chapters: Vec<String>,
}

/// A page and every file of its pipeline.
#[derive(Debug, Clone)]
pub struct Page {
    pub project: String,
    pub chapter: String,
    pub page: String,
    pub dir: PathBuf,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    /// Not produced yet.
    Missing,
    /// Produced and newer than what it is made from.
    Ok,
    /// Produced, but an input changed afterwards: regenerate it.
    Stale,
}

#[derive(Debug, Clone, Serialize)]
pub struct LangStatus {
    pub lang: String,
    /// The page has its PSD (the language can be edited).
    pub json: bool,
    pub render: Stage,
    pub psd: bool,
    /// Kept for the browser: always false (the PSD is the only source, nothing overwrites it).
    pub psd_edited: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PageStatus {
    pub page: String,
    pub raw: bool,
    pub mask: bool,
    pub clean: Stage,
    pub up: Stage,
    pub langs: Vec<LangStatus>,
    /// Newest modification of any file of the page (ms), for cache busting.
    pub stamp: u64,
    /// The page is bigger than its raw: of what (`raw`, `clean`) and how many times. None at the raw's size.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scaled: Option<Scaled>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Scaled {
    pub from: &'static str,
    /// The page's width over the raw's, to a tenth.
    pub times: f64,
}

pub fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

pub fn ms(t: Option<SystemTime>) -> u64 {
    t.and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// A user-supplied path segment (`vol1/c003`, `p094`) must stay inside the library.
pub fn safe_rel(s: &str) -> Result<()> {
    let p = Path::new(s);
    if s.is_empty() || p.is_absolute() || p.components().any(|c| !matches!(c, Component::Normal(_))) {
        bail!("invalid path: {s}");
    }
    Ok(())
}

pub fn safe_lang(l: &str) -> Result<()> {
    if l.len() < 2 || l.len() > 8 || !l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        bail!("invalid language: {l}");
    }
    Ok(())
}

fn natural_key(s: &str) -> Vec<(String, u64)> {
    let mut out = vec![];
    let mut text = String::new();
    let mut num = String::new();
    for c in s.chars() {
        if c.is_ascii_digit() {
            num.push(c);
        } else {
            if !num.is_empty() {
                out.push((std::mem::take(&mut text), num.parse().unwrap_or(0)));
                num.clear();
            }
            text.push(c);
        }
    }
    out.push((text, num.parse().unwrap_or(0)));
    out
}

/// A page's name at most this long, in bytes (a file's limit is 255, and files are named after it plus what they add:
/// `.reject.json`, `-<ms>-<n>-before.png`, " (12)").
pub const PAGE_NAME_MAX: usize = 120;

/// The name a page gets from its file's name without the extension, changed the smallest way it can be used on every
/// system and in our paths; the same rules as the app's `library::clean_page_name`. A character no file name can hold
/// becomes `_`; dots, underscores and spaces go from its start, spaces and dots from its end; a name Windows keeps for
/// itself (CON, COM1...) gets `_`; `credits`, in any case, is the credits page; a name that would read as another page's
/// file (`a.reject`: `detect/a.reject.json` is page a's) has its dot as `_`; nothing left is `pagina`.
pub fn clean_page_name(stem: &str) -> String {
    let swapped: String = stem.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { '_' } else { c }).collect();
    let bare = |s: &str| s.trim_start_matches(|c: char| c == '.' || c == '_' || c.is_whitespace()).trim_end_matches(|c: char| c == '.' || c.is_whitespace()).to_string();
    let mut out = bare(&swapped);
    if out.len() > PAGE_NAME_MAX {
        let mut end = PAGE_NAME_MAX;
        while !out.is_char_boundary(end) {
            end -= 1;
        }
        out = bare(&out[..end]);
    }
    if out.is_empty() {
        return "pagina".into();
    }
    if out.eq_ignore_ascii_case("credits") {
        return "credits".into();
    }
    let first = out.split('.').next().unwrap_or_default().to_ascii_lowercase();
    let port = |p: &str| first.strip_prefix(p).is_some_and(|n| n.len() == 1 && n.as_bytes()[0].is_ascii_digit() && n != "0");
    if ["con", "prn", "aux", "nul"].contains(&first.as_str()) || port("com") || port("lpt") {
        out.insert(first.len(), '_');
    }
    for side in [".reject", ".nums", ".fonts", ".order", ".seen"] {
        if out.to_lowercase().ends_with(side) {
            let at = out.len() - side.len();
            out.replace_range(at..at + 1, "_");
        }
    }
    out
}

/// `name`, or the first of "name (2)", "name (3)" no page in `taken` has, in any case: as Explorer does.
pub fn free_page_name(name: &str, taken: &[String]) -> String {
    let has = |n: &str| taken.iter().any(|t| t.to_lowercase() == n.to_lowercase());
    if !has(name) {
        return name.to_string();
    }
    (2..).map(|k| format!("{name} ({k})")).find(|n| !has(n)).unwrap()
}

/// Every page of a chapter's raw folder by its file's name, the credits page too.
pub fn raw_stems(project_dir: &Path, chapter: &str) -> Vec<String> {
    std::fs::read_dir(project_dir.join("raw").join(chapter))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_image(p))
        .map(|p| p.file_stem().unwrap_or_default().to_string_lossy().to_string())
        .collect()
}

pub fn sort_natural(v: &mut [String]) {
    v.sort_by_cached_key(|s| natural_key(s));
}

fn is_image(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str())).unwrap_or(false)
}

pub fn list_projects(cfg: &Config) -> Vec<String> {
    let mut out = vec![];
    if let Ok(rd) = std::fs::read_dir(&cfg.root) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with(['.', '_']) && e.path().join("raw").is_dir() {
                out.push(name);
            }
        }
    }
    sort_natural(&mut out);
    out
}

/// Chapters are the folders under `raw/` (up to 3 levels deep) that hold page images.
fn list_chapters(raw: &Path) -> Vec<String> {
    fn walk(base: &Path, dir: &Path, depth: u32, out: &mut Vec<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut has_pages = false;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if depth < 4 && !e.file_name().to_string_lossy().starts_with(['.', '_']) {
                    walk(base, &p, depth + 1, out);
                }
            } else if is_image(&p) {
                has_pages = true;
            }
        }
        if has_pages && dir != base {
            if let Ok(rel) = dir.strip_prefix(base) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    let mut out = vec![];
    walk(raw, raw, 0, &mut out);
    sort_natural(&mut out);
    out
}

/// The folders under `raw/` that aren't chapters (the ones holding chapters, and empty ones made to put chapters
/// in), as paths like chapters'.
pub fn list_folders(project_dir: &Path, chapters: &[String]) -> Vec<String> {
    fn walk(base: &Path, dir: &Path, depth: u32, out: &mut Vec<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && depth < 4 && !e.file_name().to_string_lossy().starts_with(['.', '_']) {
                if let Ok(rel) = p.strip_prefix(base) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
                walk(base, &p, depth + 1, out);
            }
        }
    }
    let raw = project_dir.join("raw");
    let mut out = vec![];
    walk(&raw, &raw, 0, &mut out);
    out.retain(|f| !chapters.contains(f));
    sort_natural(&mut out);
    out
}

pub fn project(cfg: &Config, id: &str) -> Result<Project> {
    safe_rel(id)?;
    let dir = cfg.root.join(id);
    if !dir.join("raw").is_dir() {
        bail!("unknown project: {id}");
    }
    let pc = cfg.project(id);
    // capikoma.toml's [projects.<id>] first, then rules.yaml's obra (where the projects made in Capikoma keep it)
    let obra = rules_obra(&dir);
    let ystr = |k: &str| obra.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let ylangs = obra.get("idiomas").and_then(|v| v.as_sequence()).map(|s| s.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>());
    let langs = pc.langs.clone().or(ylangs).filter(|l| !l.is_empty()).unwrap_or_else(|| cfg.langs.clone());
    let chapters = list_chapters(&dir.join("raw"));
    // (the raw's escalado, what an older app reads as the work's scale)
    let up = crate::projectcfg::upscale_defaults(&cfg.root, id).unwrap_or_default();
    let scale = if up.escalado == crate::projectcfg::Escalado::Raw { up.scale_or_2() as u32 } else { 1 };
    Ok(Project {
        id: id.to_string(),
        base_lang: pc.base_lang.or_else(|| ystr("idioma_base")).unwrap_or_else(|| langs.first().cloned().unwrap_or_else(|| "es".into())),
        source_lang: pc.source_lang.or_else(|| ystr("idioma_original")).unwrap_or_else(|| "en".into()),
        langs,
        scale,
        chapters,
    })
}

/// rules.yaml's `obra` mapping (empty when there is none).
pub fn rules_obra(dir: &Path) -> serde_yaml::Mapping {
    std::fs::read_to_string(dir.join("rules.yaml"))
        .ok()
        .and_then(|t| serde_yaml::from_str::<serde_yaml::Value>(&t).ok())
        .and_then(|v| v.get("obra").and_then(|o| o.as_mapping()).cloned())
        .unwrap_or_default()
}

/// One-time (remove after 2026-11-21, with projectcfg::move_old_escala): rules.yaml's old `obra.escala` line taken out.
/// The file's other lines and comments stay as they are.
pub fn drop_rules_escala(dir: &Path) -> Result<()> {
    let p = dir.join("rules.yaml");
    let text = std::fs::read_to_string(&p)?;
    let mut in_obra = false;
    let mut out: Vec<&str> = vec![];
    for l in text.lines() {
        if !l.starts_with([' ', '\t', '#']) && !l.trim().is_empty() {
            in_obra = l.trim_end() == "obra:";
        } else if in_obra && l.trim_start().starts_with("escala:") {
            continue;
        }
        out.push(l);
    }
    crate::store::write_atomic(&p, (out.join("\n") + "\n").as_bytes())
}

/// A chapter uploaded already upscaled (`raw/<chapter>/.upscaled`): its PSDs take the raw as it is, no upscale.
pub fn chapter_upscaled(project_dir: &Path, chapter: &str) -> bool {
    project_dir.join("raw").join(chapter).join(".upscaled").exists()
}

/// Every folder of a chapter in the project (raw, pages and each one below .capikoma), for moving it as a whole.
pub fn chapter_dirs(project_dir: &Path, chapter: &str) -> Vec<PathBuf> {
    let mut out = vec![project_dir.join("raw").join(chapter), project_dir.join("pages").join(chapter)];
    let v = project_dir.join(".capikoma");
    let mut stack = vec![(v.clone(), 0)];
    while let Some((d, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if !p.is_dir() || (depth == 0 && matches!(name.as_str(), "trash" | "work" | "tmp")) {
                continue;
            }
            if depth < 2 {
                stack.push((p.clone(), depth + 1));
            }
        }
        if d != v {
            out.push(d.join(chapter));
        }
    }
    out.retain(|p| p.exists());
    out.sort();
    out.dedup();
    out
}

pub fn list_pages(project_dir: &Path, chapter: &str) -> Vec<String> {
    let mut out = vec![];
    if let Ok(rd) = std::fs::read_dir(project_dir.join("raw").join(chapter)) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && is_image(&p) {
                let stem = p.file_stem().unwrap_or_default().to_string_lossy().to_string();
                if !SKIP_PAGES.contains(&stem.as_str()) && !out.contains(&stem) {
                    out.push(stem);
                }
            }
        }
    }
    sort_natural(&mut out);
    // the order set by hand (raw/<chapter>/.order, a JSON list of pages): those first, in that order, then the rest
    if let Some(order) = std::fs::read(project_dir.join("raw").join(chapter).join(".order")).ok().and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok()) {
        let mut sorted: Vec<String> = order.into_iter().filter(|p| out.contains(p)).collect();
        sorted.dedup();
        for p in out {
            if !sorted.contains(&p) {
                sorted.push(p);
            }
        }
        return sorted;
    }
    out
}

/// The page `pg` names in a chapter: its full name, `#N` (its place, from 1), or a piece of its name that only one page
/// has (`p003` or `3` in «Fire Punch - (v01) - p003 [dig]»). Err: none, or which ones it could be.
pub fn resolve_page(project_dir: &Path, chapter: &str, pg: &str) -> std::result::Result<String, String> {
    let pages = list_pages(project_dir, chapter);
    if pages.iter().any(|p| p == pg) {
        return Ok(pg.to_string());
    }
    let want = pg.trim().trim_start_matches('#');
    if pg.trim().starts_with('#') {
        return want.parse::<usize>().ok().and_then(|n| pages.get(n.wrapping_sub(1)).cloned()).ok_or_else(|| format!("no page #{want}: the chapter has {}", pages.len()));
    }
    // (a token's letters and number: `p003` is ("p", 3), `12` ("", 12); a volume's `v01` never stands for a page)
    let number = |t: &str| -> Option<(String, u64)> {
        let letters = t.trim_end_matches(|c: char| c.is_ascii_digit());
        (letters.len() <= 2 && letters.len() < t.len() && letters.chars().all(|c| c.is_ascii_alphabetic()) && !matches!(letters, "v" | "vol" | "ch" | "c"))
            .then(|| Some((letters.to_string(), t[letters.len()..].parse().ok()?)))
            .flatten()
    };
    let wanted = want.to_lowercase();
    let n = number(&wanted);
    let same = |t: &str| match (&n, number(t)) {
        // (`p3` is `p003`; a bare `3` is any page number: `p003`, `003`)
        (Some((wl, wn)), Some((tl, tn))) => *wn == tn && (wl.is_empty() || *wl == tl),
        _ => false,
    };
    let hits: Vec<&String> = pages
        .iter()
        .filter(|p| {
            let low = p.to_lowercase();
            low.split(|c: char| !c.is_alphanumeric()).filter(|t| !t.is_empty()).any(|t| t == wanted || same(t))
        })
        .collect();
    match hits.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(format!("no page `{pg}` in {chapter}: {} pages, the first {:?}; GET pages?p=&ch= lists them", pages.len(), pages.first().map(String::as_str).unwrap_or(""))),
        many => Err(format!("`{pg}` could be {} pages: {:?}", many.len(), many.iter().take(5).collect::<Vec<_>>())),
    }
}

/// The pages of a chapter nobody translates (a cover, an index, credits: `raw/<chapter>/.skip`, a JSON list): the
/// chapter's own flows (chapter mode, its translator, its tools) leave them out; they stay in the chapter.
pub fn skipped_pages(project_dir: &Path, chapter: &str) -> Vec<String> {
    std::fs::read(project_dir.join("raw").join(chapter).join(".skip")).ok().and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok()).unwrap_or_default()
}

/// A page marked as not translated, or put back. -> the chapter's skipped pages now.
pub fn skip_page(project_dir: &Path, chapter: &str, page: &str, skip: bool) -> Result<Vec<String>> {
    let mut l = skipped_pages(project_dir, chapter);
    l.retain(|p| p != page);
    if skip {
        l.push(page.to_string());
    }
    crate::store::write_atomic(&project_dir.join("raw").join(chapter).join(".skip"), &serde_json::to_vec(&l)?)?;
    Ok(l)
}

/// Every file of one page, wherever it lives in the project (raw, PSD, views, caches, history, base).
pub fn page_files(project_dir: &Path, chapter: &str, page: &str) -> Vec<PathBuf> {
    let mut out = vec![];
    for d in chapter_dirs(project_dir, chapter) {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let name = e.file_name().to_string_lossy().to_string();
            if stem == page || (p.is_dir() && name == page) {
                out.push(p);
            }
        }
    }
    out
}

impl Page {
    pub fn new(cfg: &Config, project: &str, chapter: &str, page: &str) -> Result<Page> {
        safe_rel(project)?;
        safe_rel(chapter)?;
        safe_rel(page)?;
        if page.contains('/') {
            bail!("invalid page: {page}");
        }
        let dir = cfg.root.join(project);
        if !dir.join("raw").join(chapter).is_dir() {
            bail!("unknown chapter: {project}/{chapter}");
        }
        Ok(Page { project: project.into(), chapter: chapter.into(), page: page.into(), dir })
    }

    fn file(&self, layer: &str, ext: &str) -> PathBuf {
        self.dir.join(layer).join(&self.chapter).join(format!("{}.{ext}", self.page))
    }

    /// Where the page's base came from (page.py base_note): `raw` (the raw itself), `resize` (enlarged without AI), `upscale`
    /// or `upscale_clean` (of the page's clean view); None for pages made before it was kept.
    pub fn base_source(&self) -> Option<String> {
        let p = self.dir.join(".capikoma").join("base").join(&self.chapter).join(format!("{}.json", self.page));
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
        v.as_array()?.last()?["source"].as_str().map(str::to_string)
    }
    /// What the base holds of the page's cleaning (`upscale_clean`: page.py flattened those clean layers into it): when, and
    /// the layers' names. (0, []) for any other base.
    pub fn base_inside(&self) -> (u64, Vec<String>) {
        let p = self.dir.join(".capikoma").join("base").join(&self.chapter).join(format!("{}.json", self.page));
        let v: Option<serde_json::Value> = std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let Some(last) = v.as_ref().and_then(|v| v.as_array()).and_then(|a| a.last()) else { return (0, vec![]) };
        let names = last["inside"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        (last["at"].as_u64().unwrap_or(0), names)
    }

    /// Whether the page has no lettering at all (its items read, none found): its clean view is the raw as it is (Fire
    /// Punch c001's pages of art only couldn't be upscaled from the clean).
    pub fn no_lettering(&self) -> bool {
        let p = self.dir.join(".capikoma").join("detect").join(&self.chapter).join(format!("{}.order.json", self.page));
        let v: Option<serde_json::Value> = std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok());
        v.as_ref().and_then(|v| v["items"].as_array()).is_some_and(|items| items.is_empty())
    }

    /// Why this page's clean view can't be upscaled now, in the app's words. None: it can, to `scale` times its size.
    pub fn clean_upscale_blocked(&self, scale: f64) -> Option<String> {
        let tree = std::fs::read(self.layers_cache()).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        let cleaned = tree.as_ref().and_then(|t| t["groups"]["clean"]["children"].as_array()).is_some_and(|c| c.iter().any(|x| x["visible"] != false));
        let waits = std::fs::read(self.dir.join(".capikoma").join("pending").join(&self.chapter).join(format!("{}.json", self.page)))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .and_then(|v| v.as_array().map(Vec::len))
            .unwrap_or(0);
        let big = match (self.psd_size(), self.raw_size()) {
            (Some((p, _)), Some((r, _))) if r > 0 => f64::from(p) * scale > f64::from(r) * 8.0,
            _ => false,
        };
        if !cleaned && !self.no_lettering() {
            Some("No hay limpieza para escalar".into())
        } else if waits > 0 {
            Some(if waits == 1 { "Falta limpiar 1 texto".into() } else { format!("Faltan limpiar {waits} textos") })
        } else if big {
            Some("A esa escala la página pasaría de 8 veces la raw".into())
        } else {
            None
        }
    }

    pub fn raw(&self) -> Option<PathBuf> {
        IMAGE_EXTS.iter().map(|e| self.file("raw", e)).find(|p| p.exists())
    }
    /// The page PSD.
    pub fn psd(&self) -> PathBuf {
        self.file("pages", "psd")
    }
    /// A view of the PSD: `raw` (base), `clean` (base + clean) or a language code.
    pub fn render(&self, view: &str) -> PathBuf {
        self.dir.join(".capikoma").join("render").join(view).join(&self.chapter).join(format!("{}.png", self.page))
    }
    /// The page's mask (page.py mask_path): what its clean erases, as the person can correct it.
    pub fn mask_file(&self) -> PathBuf {
        self.dir.join(".capikoma").join("mask").join(&self.chapter).join(format!("{}.json", self.page))
    }
    /// The PSD's layer tree, rebuilt by page.py whenever the PSD is saved.
    pub fn layers_cache(&self) -> PathBuf {
        self.dir.join(".capikoma").join("cache").join("layers").join(&self.chapter).join(format!("{}.json", self.page))
    }
    pub fn clean(&self) -> PathBuf {
        self.render("clean")
    }
    pub fn up(&self) -> PathBuf {
        self.render("raw")
    }
    /// Optimizar's copy of a view in `fmt` (webp, png, jpg), kept with the chapter's upload plan
    /// (`.capikoma/publish/<view>/<chapter>/<fmt>/<page>.<fmt>`); optimize.py keeps its record beside it (`.json`).
    pub fn optimized(&self, view: &str, fmt: &str) -> PathBuf {
        self.dir.join(".capikoma").join("publish").join(view).join(&self.chapter).join(fmt).join(format!("{}.{fmt}", self.page))
    }
    /// What optimize.py says of `optimized(view, fmt)` (before, after, how, psnr, ssim), when it is still the view's: made
    /// from the view's picture as it is now (its size and mtime).
    pub fn optimized_record(&self, view: &str, fmt: &str) -> Option<serde_json::Value> {
        let out = self.optimized(view, fmt);
        let rec: serde_json::Value = serde_json::from_slice(&std::fs::read(out.with_extension(format!("{fmt}.json"))).ok()?).ok()?;
        let src = std::fs::metadata(self.render(view)).ok()?;
        let after = std::fs::metadata(&out).ok()?.len();
        let ns = src.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos() as u64;
        (rec["format"] == fmt && rec["before"].as_u64() == Some(src.len()) && rec["after"].as_u64() == Some(after) && rec["src_mtime_ns"].as_u64() == Some(ns)).then_some(rec)
    }
    pub fn type_png(&self, lang: &str) -> PathBuf {
        self.render(lang)
    }

    /// Image file of a viewer layer: `raw` (the source), `up` (the upscaled base), `clean` or a language code.
    pub fn layer(&self, layer: &str) -> Option<PathBuf> {
        let p = match layer {
            "raw" => return self.raw(),
            "clean" => self.clean(),
            "up" => self.up(),
            // the page as the AI has it while it works (page.py live_path)
            "live" => self.dir.join(".capikoma").join("cache").join("live").join(&self.chapter).join(format!("{}.jpg", self.page)),
            l => {
                safe_lang(l).ok()?;
                self.type_png(l)
            }
        };
        p.exists().then_some(p)
    }

    pub fn key(&self) -> String {
        format!("{}/{}/{}", self.project, self.chapter, self.page)
    }

    /// Every view is made from the PSD: a view older than the PSD (by more than the save itself) is stale.
    pub fn status(&self, langs: &[String]) -> PageStatus {
        let raw = self.raw();
        let psd = mtime(&self.psd());
        let stage = |out: Option<SystemTime>| match (out, psd) {
            (None, _) | (_, None) => Stage::Missing,
            (Some(o), Some(p)) if ms(Some(p)) > ms(Some(o)) + 1500 => Stage::Stale,
            _ => Stage::Ok,
        };
        let (clean, up) = (mtime(&self.clean()), mtime(&self.up()));
        let mut stamp = ms(raw.as_deref().and_then(mtime)).max(ms(psd)).max(ms(clean)).max(ms(up));
        let langs = langs
            .iter()
            .map(|l| {
                let png = mtime(&self.type_png(l));
                stamp = stamp.max(ms(png));
                LangStatus { lang: l.clone(), json: psd.is_some(), render: stage(png), psd: psd.is_some(), psd_edited: false }
            })
            .collect();
        let scaled = psd.and(self.scaled());
        PageStatus { page: self.page.clone(), raw: raw.is_some(), mask: psd.is_some(), clean: stage(clean), up: stage(up), langs, stamp, scaled }
    }

    /// Whether the page is bigger than its raw (two headers read), and from what its base was made.
    pub fn scaled(&self) -> Option<Scaled> {
        let ((w, _), (rw, _)) = (self.psd_size()?, self.raw_size()?);
        if rw == 0 || w as f64 <= rw as f64 * 1.01 {
            return None;
        }
        let from = if self.base_source().as_deref() == Some("upscale_clean") { "clean" } else { "raw" };
        Some(Scaled { from, times: (w as f64 / rw as f64 * 10.0).round() / 10.0 })
    }

    /// Whether the page's PSD is `s` times its raw (a few px of rounding aside).
    pub fn is_times(&self, s: u32) -> bool {
        match (self.raw_size(), self.psd_size()) {
            (Some((rw, rh)), Some((pw, ph))) => pw.abs_diff(rw * s) <= s + 2 && ph.abs_diff(rh * s) <= s + 2,
            _ => false,
        }
    }

    pub fn raw_size(&self) -> Option<(u32, u32)> {
        image::image_dimensions(self.raw()?).ok()
    }

    /// The PSD's width and height, from its header (no view rendered yet).
    pub fn psd_size(&self) -> Option<(u32, u32)> {
        use std::io::Read;
        let mut h = [0u8; 26];
        std::fs::File::open(self.psd()).ok()?.read_exact(&mut h).ok()?;
        if &h[..4] != b"8BPS" {
            return None;
        }
        let n = |i: usize| u32::from_be_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]]);
        Some((n(18), n(14)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page_in(dir: &Path) -> Page {
        Page { project: "obra".into(), chapter: "c1".into(), page: "p001".into(), dir: dir.to_path_buf() }
    }

    #[test]
    fn a_pages_name_is_its_files() {
        for (from, to) in NAMES {
            assert_eq!(clean_page_name(from), *to, "{from:?}");
        }
        let long = "ñ".repeat(100);
        let cut = clean_page_name(&long);
        assert_eq!((cut.len(), cut.chars().count()), (120, 60), "whole letters, up to the cap");
        assert_eq!(clean_page_name(&format!("{} .png", "a".repeat(119))), format!("{} .png", "a".repeat(119)).chars().take(120).collect::<String>().trim_end().to_string());
        let taken = ["Scan".to_string(), "scan (2)".to_string(), "p177".to_string()];
        assert_eq!(free_page_name("scan", &taken), "scan (3)", "compared without case");
        assert_eq!(free_page_name("P177", &taken), "P177 (2)");
        assert_eq!(free_page_name("nuevo", &taken), "nuevo");
    }

    /// The same table as the app's `library::tests::NAMES`.
    const NAMES: &[(&str, &str)] = &[
        ("p177", "p177"),
        ("1", "1"),
        ("Scan 02 (final)", "Scan 02 (final)"),
        ("página ñandú", "página ñandú"),
        ("cap-01", "cap-01"),
        ("cap_01", "cap_01"),
        ("cap.1", "cap.1"),
        ("a:b*c?d", "a_b_c_d"),
        ("a/b\\c", "a_b_c"),
        ("<x>|\"y\"", "x___y_"),
        ("con\ttrol", "con_trol"),
        ("  hola  ", "hola"),
        ("..hola..", "hola"),
        ("_hola", "hola"),
        ("__.hola", "hola"),
        ("hola_", "hola_"),
        ("...", "pagina"),
        ("", "pagina"),
        ("credits", "credits"),
        ("CREDITS", "credits"),
        ("Créditos", "Créditos"),
        ("credits 2", "credits 2"),
        ("CON", "CON_"),
        ("nul.1", "nul_.1"),
        ("COM1", "COM1_"),
        ("com0", "com0"),
        ("console", "console"),
        ("a.reject", "a_reject"),
        ("a.Order", "a_Order"),
    ];

    #[test]
    fn the_old_escala_becomes_the_works_escalado_once() {
        use crate::projectcfg::{move_old_escala, upscale_defaults, upscale_refused, Escalado};
        let root = std::env::temp_dir().join(format!("capikoma-escala-{}", std::process::id()));
        for (w, rules) in [("dos", "# mi obra\nobra:\n  titulo: \"T\"  # el suyo\n  escala: 2       # vieja\nfuentes:\n  - uso: x\n"), ("uno", "obra:\n  escala: 1\n"), ("nada", "obra:\n  titulo: X\n")] {
            std::fs::create_dir_all(root.join(w)).unwrap();
            std::fs::write(root.join(w).join("rules.yaml"), rules).unwrap();
        }
        // (a work that saved its upscale's options keeps them)
        std::fs::create_dir_all(root.join("dos/.capikoma")).unwrap();
        std::fs::write(root.join("dos/.capikoma/upscale.json"), r#"{"scale":4,"model":"manga","tile":256}"#).unwrap();
        for w in ["dos", "uno", "nada"] {
            move_old_escala(&root, w);
        }
        let d = upscale_defaults(&root, "dos").unwrap();
        assert_eq!((d.escalado, d.scale, d.model.as_str(), d.opts.tile), (Escalado::Raw, 2, "manga", 256));
        let t = std::fs::read_to_string(root.join("dos/rules.yaml")).unwrap();
        assert_eq!(t, "# mi obra\nobra:\n  titulo: \"T\"  # el suyo\nfuentes:\n  - uso: x\n");
        assert!(upscale_defaults(&root, "uno").is_none() && !std::fs::read_to_string(root.join("uno/rules.yaml")).unwrap().contains("escala"), "1 was sin escalar");
        assert_eq!(std::fs::read_to_string(root.join("nada/rules.yaml")).unwrap(), "obra:\n  titulo: X\n", "nothing to move: untouched");
        // (once: the line is gone, a second start changes nothing)
        std::fs::write(root.join("dos/.capikoma/upscale.json"), r#"{"scale":2,"escalado":"clean"}"#).unwrap();
        move_old_escala(&root, "dos");
        assert_eq!(upscale_defaults(&root, "dos").unwrap().escalado, Escalado::Clean);
        // what each escalado lets through
        assert!(upscale_refused(&root, "nada", false, 2).unwrap().starts_with("Esta obra no se escala"));
        assert!(upscale_refused(&root, "dos", false, 0).unwrap().starts_with("En esta obra se escala la limpia"));
        assert_eq!(upscale_refused(&root, "dos", true, 0), None);
        assert!(upscale_refused(&root, "dos", true, 4).unwrap().starts_with("En esta obra se escala a 2x"));
        assert!(upscale_refused(&root, "dos", true, 2).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_clean_upscale_says_why_not_and_what_is_inside() {
        let dir = std::env::temp_dir().join(format!("capikoma-upclean-{}", std::process::id()));
        let page = page_in(&dir);
        assert_eq!(page.clean_upscale_blocked(2.0).as_deref(), Some("No hay limpieza para escalar"));
        assert_eq!(page.base_inside(), (0, vec![]));
        // (a page read with no lettering: its clean is the raw)
        let det = dir.join(".capikoma/detect/c1/p001.order.json");
        std::fs::create_dir_all(det.parent().unwrap()).unwrap();
        std::fs::write(&det, r#"{"items":[]}"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0), None, "no text: nothing to clean");
        std::fs::write(&det, r#"{"items":[{"n":1}]}"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0).as_deref(), Some("No hay limpieza para escalar"));
        let (cache, pend, base) = (page.layers_cache(), dir.join(".capikoma/pending/c1/p001.json"), dir.join(".capikoma/base/c1/p001.json"));
        for f in [&cache, &pend, &base] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        }
        std::fs::write(&cache, r#"{"groups":{"clean":{"children":[{"name":"a","visible":false}]}}}"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0).as_deref(), Some("No hay limpieza para escalar"), "a hidden layer isn't in the picture");
        std::fs::write(&cache, r#"{"groups":{"clean":{"children":[{"name":"a"}]}}}"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0), None);
        std::fs::write(&pend, r#"[{"name":"f"}]"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0).as_deref(), Some("Falta limpiar 1 texto"));
        std::fs::write(&pend, r#"[{"name":"f"},{"name":"g"}]"#).unwrap();
        assert_eq!(page.clean_upscale_blocked(2.0).as_deref(), Some("Faltan limpiar 2 textos"));
        std::fs::write(&base, r#"[{"at":1,"source":"raw"},{"at":9,"source":"upscale_clean","inside":["fragment_1_1","retoque_2"]}]"#).unwrap();
        assert_eq!(page.base_inside(), (9, vec!["fragment_1_1".to_string(), "retoque_2".to_string()]));
        assert_eq!(page.base_source().as_deref(), Some("upscale_clean"));
        std::fs::write(&base, r#"[{"at":9,"source":"upscale_clean","inside":["a"]},{"at":10,"source":"raw"}]"#).unwrap();
        assert_eq!(page.base_inside(), (10, vec![]), "only the last note counts");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn psd_size_comes_from_the_header() {
        let dir = std::env::temp_dir().join(format!("capikoma-psd-size-{}", std::process::id()));
        let page = page_in(&dir);
        std::fs::create_dir_all(page.psd().parent().unwrap()).unwrap();
        // 8BPS, version 1, 6 reserved bytes, 3 channels, height 4950, width 3450, depth 8, RGB; then nothing
        let mut h = b"8BPS\x00\x01\x00\x00\x00\x00\x00\x00\x00\x03".to_vec();
        h.extend(4950u32.to_be_bytes());
        h.extend(3450u32.to_be_bytes());
        h.extend([0, 8, 0, 3]);
        std::fs::write(page.psd(), &h).unwrap();
        assert_eq!(page.psd_size(), Some((3450, 4950)));
        // (bigger than its raw: scaled, from the raw unless its base was made from the clean page)
        let raw = page.file("raw", "png");
        std::fs::create_dir_all(raw.parent().unwrap()).unwrap();
        image::RgbImage::new(1725, 2475).save(&raw).unwrap();
        assert_eq!(page.scaled(), Some(Scaled { from: "raw", times: 2.0 }));
        // (an upscale of its clean view at x2 again would make it x4: api.rs already_scaled)
        assert!(page.is_times(2) && !page.is_times(4) && !page.is_times(1));
        let base = dir.join(".capikoma/base/c1/p001.json");
        std::fs::create_dir_all(base.parent().unwrap()).unwrap();
        std::fs::write(&base, r#"[{"at":9,"source":"upscale_clean"}]"#).unwrap();
        assert_eq!(page.status(&[]).scaled, Some(Scaled { from: "clean", times: 2.0 }));
        image::RgbImage::new(3450, 4950).save(&raw).unwrap();
        assert_eq!(page.scaled(), None, "at the raw's size");
        std::fs::write(page.psd(), b"not a psd at all, but long enough").unwrap();
        assert_eq!(page.psd_size(), None);
        std::fs::remove_file(page.psd()).unwrap();
        assert_eq!(page.psd_size(), None, "no PSD: no size");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
