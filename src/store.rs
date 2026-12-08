//! Capikoma's own state, kept next to the pipeline files under `<project>/.capikoma/`:
//! review notes, per-page approvals and the edit history that makes every save revertible.

use crate::library::{ms, Page};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

pub fn now_ms() -> u64 {
    ms(Some(SystemTime::now()))
}

/// Write via a temp file + rename so a crash never leaves half a JSON behind.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))?;
    Ok(())
}

/// Reads a JSON file; a missing or unreadable file gives the default (unreadable ones are logged).
pub fn read_json<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    let Ok(b) = std::fs::read(path) else { return T::default() };
    serde_json::from_slice(strip_bom(&b)).unwrap_or_else(|e| {
        tracing::warn!("{} is unreadable: {e}", path.display());
        T::default()
    })
}

/// Like `read_json`, for Capikoma's own state files that get rewritten: an unreadable one is moved aside
/// first, so the next save does not destroy it.
pub fn read_state<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    let Ok(b) = std::fs::read(path) else { return T::default() };
    serde_json::from_slice(strip_bom(&b)).unwrap_or_else(|e| {
        let bad = path.with_extension(format!("bad-{}.json", now_ms()));
        tracing::warn!("{} is unreadable ({e}); moved to {} and starting empty", path.display(), bad.display());
        let _ = std::fs::rename(path, &bad);
        T::default()
    })
}

pub fn strip_bom(b: &[u8]) -> &[u8] {
    b.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(b)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum NoteStatus {
    Open,
    Done,
    Dismissed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Note {
    pub id: String,
    pub chapter: String,
    pub page: String,
    /// Layer the note was drawn on (`raw`, `clean`, `up`, `es`, ...).
    pub layer: String,
    /// The step of the page it is about (`base`, `clean`, `texts`, `tr:en`, `review`); older notes have none.
    #[serde(default)]
    pub step: String,
    /// Region as fractions of the page: x, y, w, h.
    pub rect: [f64; 4],
    pub text: String,
    pub status: NoteStatus,
    /// What was done about it (written by the AI or by hand).
    #[serde(default)]
    pub reply: String,
    /// `human` or `ai`.
    pub author: String,
    pub created: u64,
    pub updated: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct NotesFile {
    notes: Vec<Note>,
}

/// Review state of one page in one language.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Review {
    /// Ready for a human look.
    Review,
    Approved,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ReviewFile {
    /// chapter -> page -> lang -> state
    pages: BTreeMap<String, BTreeMap<String, BTreeMap<String, Review>>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HistoryEntry {
    pub id: String,
    pub kind: String,
    pub at: u64,
    pub by: String,
    /// `by` in words for the Versiones list: an account's name, an agent's (api.rs `named_history`).
    #[serde(default)]
    pub name: String,
    pub bytes: u64,
    /// The groups the change after this version touched (`base`, `clean`, `lang_es`, `clean~undo<ms>` for a revert).
    #[serde(default)]
    pub tags: Vec<String>,
}

pub struct Store {
    root: PathBuf,
    lock: Mutex<()>,
}

impl Store {
    pub fn new(root: PathBuf) -> Self {
        Self { root, lock: Mutex::new(()) }
    }

    fn dir(&self, project: &str) -> PathBuf {
        self.root.join(project).join(".capikoma")
    }

    // ---- notes ----

    pub fn notes(&self, project: &str, chapter: Option<&str>) -> Vec<Note> {
        let f: NotesFile = read_state(&self.dir(project).join("notes.json"));
        f.notes.into_iter().filter(|n| chapter.map_or(true, |c| n.chapter == c)).collect()
    }

    fn edit_notes<R>(&self, project: &str, f: impl FnOnce(&mut Vec<Note>) -> Result<R>) -> Result<R> {
        let _g = self.lock.lock().unwrap();
        let path = self.dir(project).join("notes.json");
        let mut file: NotesFile = read_state(&path);
        let r = f(&mut file.notes)?;
        write_atomic(&path, &serde_json::to_vec_pretty(&file)?)?;
        Ok(r)
    }

    pub fn add_note(&self, project: &str, mut note: Note) -> Result<Note> {
        let t = now_ms();
        note.id = format!("n{t}");
        note.created = t;
        note.updated = t;
        self.edit_notes(project, |v| {
            while v.iter().any(|n| n.id == note.id) {
                note.id.push('x');
            }
            v.push(note.clone());
            Ok(note)
        })
    }

    pub fn update_note(&self, project: &str, id: &str, status: Option<NoteStatus>, reply: Option<String>, text: Option<String>) -> Result<Note> {
        self.edit_notes(project, |v| {
            let Some(n) = v.iter_mut().find(|n| n.id == id) else { bail!("unknown note {id}") };
            if let Some(s) = status {
                n.status = s;
            }
            if let Some(r) = reply {
                n.reply = r;
            }
            if let Some(t) = text {
                n.text = t;
            }
            n.updated = now_ms();
            Ok(n.clone())
        })
    }

    pub fn delete_note(&self, project: &str, id: &str) -> Result<()> {
        self.edit_notes(project, |v| {
            v.retain(|n| n.id != id);
            Ok(())
        })
    }

    /// One-time import of the feedback the old desktop viewer kept in `<root>/visor-state.json`.
    pub fn import_legacy(&self, project: &str) -> Result<usize> {
        let marker = self.dir(project).join("legacy-imported");
        if marker.exists() {
            return Ok(0);
        }
        let legacy: serde_json::Value = read_json(&self.root.join("visor-state.json"));
        let mut n = 0;
        if let Some(chs) = legacy.get("feedback").and_then(|f| f.get(project)).and_then(|v| v.as_object()) {
            for (ch, list) in chs {
                for it in list.as_array().into_iter().flatten() {
                    let r: Vec<f64> = it["rect"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
                    if r.len() != 4 {
                        continue;
                    }
                    let created = it["created"].as_u64().unwrap_or_else(now_ms);
                    let note = Note {
                        id: format!("legacy-{}", it["id"].as_str().unwrap_or("x")),
                        chapter: ch.clone(),
                        page: it["page"].as_str().unwrap_or_default().to_string(),
                        layer: it["layer"].as_str().unwrap_or("raw").to_string(),
                        step: String::new(),
                        rect: [r[0], r[1], r[2], r[3]],
                        text: it["note"].as_str().unwrap_or_default().trim().to_string(),
                        status: NoteStatus::Open,
                        reply: String::new(),
                        author: "human".into(),
                        created,
                        updated: created,
                    };
                    self.edit_notes(project, |v| {
                        if !v.iter().any(|x| x.id == note.id) {
                            v.push(note);
                            n += 1;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        write_atomic(&marker, b"1")?;
        Ok(n)
    }

    // ---- review ----

    pub fn reviews(&self, project: &str, chapter: &str) -> BTreeMap<String, BTreeMap<String, Review>> {
        let f: ReviewFile = read_state(&self.dir(project).join("review.json"));
        f.pages.get(chapter).cloned().unwrap_or_default()
    }

    /// A chapter renamed: its notes and approvals follow it.
    pub fn rename_chapter(&self, project: &str, from: &str, to: &str) -> Result<()> {
        self.edit_notes(project, |notes| {
            for n in notes.iter_mut().filter(|n| n.chapter == from) {
                n.chapter = to.to_string();
            }
            Ok(())
        })?;
        let _g = self.lock.lock().unwrap();
        let path = self.dir(project).join("review.json");
        let mut f: ReviewFile = read_state(&path);
        if let Some(v) = f.pages.remove(from) {
            f.pages.insert(to.to_string(), v);
            write_atomic(&path, &serde_json::to_vec_pretty(&f)?)?;
        }
        Ok(())
    }

    /// A page moved to another chapter: its notes and approvals go with it.
    pub fn move_page(&self, project: &str, from: &str, page: &str, to: &str) -> Result<()> {
        self.edit_notes(project, |notes| {
            for n in notes.iter_mut().filter(|n| n.chapter == from && n.page == page) {
                n.chapter = to.to_string();
            }
            Ok(())
        })?;
        let _g = self.lock.lock().unwrap();
        let path = self.dir(project).join("review.json");
        let mut f: ReviewFile = read_state(&path);
        let Some(v) = f.pages.get_mut(from).and_then(|c| c.remove(page)) else { return Ok(()) };
        if f.pages.get(from).is_some_and(BTreeMap::is_empty) {
            f.pages.remove(from);
        }
        f.pages.entry(to.to_string()).or_default().insert(page.to_string(), v);
        write_atomic(&path, &serde_json::to_vec_pretty(&f)?)
    }

    pub fn set_review(&self, project: &str, chapter: &str, page: &str, lang: &str, state: Option<Review>) -> Result<()> {
        let _g = self.lock.lock().unwrap();
        let path = self.dir(project).join("review.json");
        let mut f: ReviewFile = read_state(&path);
        let langs = f.pages.entry(chapter.into()).or_default().entry(page.into()).or_default();
        match state {
            Some(s) => {
                langs.insert(lang.into(), s);
            }
            None => {
                langs.remove(lang);
            }
        }
        write_atomic(&path, &serde_json::to_vec_pretty(&f)?)
    }

    // ---- history ----

    fn history_dir(&self, page: &Page) -> PathBuf {
        self.dir(&page.project).join("history").join(&page.chapter).join(&page.page)
    }

    pub fn history(&self, page: &Page) -> Vec<HistoryEntry> {
        let mut out = vec![];
        if let Ok(rd) = std::fs::read_dir(self.history_dir(page)) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                // (an older version kept as what changed against the next newer one, page.py `history_shrink`: listed by its PSD's name)
                let name = name.strip_suffix(".delta").filter(|n| n.ends_with(".psd")).map(str::to_string).unwrap_or(name);
                // Versions of the page PSD (page.py keeps them before every save), and of its guion before an agent replaced it whole (script.<lang>@…json).
                let Some(stem) = name.strip_suffix(".psd").filter(|s| s.starts_with("psd@")).or_else(|| name.strip_suffix(".json").filter(|s| s.starts_with("script."))) else { continue };
                // psd@<ms>@<by>[@<groups the change touched, + separated>]
                let parts: Vec<&str> = stem.splitn(4, '@').collect();
                if parts.len() >= 3 {
                    out.push(HistoryEntry {
                        id: name.clone(),
                        kind: parts[0].split('.').next().unwrap_or("psd").into(),
                        at: parts[1].parse().unwrap_or(0),
                        by: unquote(parts[2]),
                        name: String::new(),
                        tags: parts.get(3).map(|t| t.split('+').map(str::to_string).collect()).unwrap_or_default(),
                        bytes: e.metadata().map(|m| m.len()).unwrap_or(0),
                    });
                }
            }
        }
        out.sort_by(|a, b| b.at.cmp(&a.at));
        out
    }

    pub fn history_read(&self, page: &Page, id: &str) -> Result<Vec<u8>> {
        if id.contains(['/', '\\']) || id.contains("..") {
            bail!("invalid history id");
        }
        Ok(std::fs::read(self.history_dir(page).join(id))?)
    }
}

/// A version's author as its file name keeps it (page.py `history_who`): the name whole, percent-encoded.
pub fn quote(by: &str) -> String {
    let by: String = by.trim().chars().take(60).collect();
    let out: String = by.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
    if out.is_empty() { "human".into() } else { out }
}

/// The name `quote` kept (an older file's, already plain, stays as it is).
pub fn unquote(s: &str) -> String {
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        match (b[i], b.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok())) {
            (b'%', Some(v)) => {
                out.push(v);
                i += 3;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_versions_author_comes_back_whole() {
        for by in ["agente:Claude", "Ana_99", "Ébano", "a@b/c+d"] {
            let q = quote(by);
            assert!(!q.contains(['@', '/', '+', ':']), "{q}");
            assert_eq!(unquote(&q), by);
        }
        assert_eq!(quote(" "), "human");
        // (a version from before: its plain name as it is)
        assert_eq!(unquote("agenteclaude"), "agenteclaude");
        assert_eq!(unquote("50%"), "50%");
    }

    #[test]
    fn versions_kept_as_differences_are_listed_by_their_psd() {
        let root = std::env::temp_dir().join(format!("capikoma-store-hist-{}", std::process::id()));
        let d = root.join("w/.capikoma/history/c1/p1");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("psd@200@ana@clean.psd"), "whole").unwrap();
        std::fs::write(d.join("psd@100@ana@lang_es.psd.delta"), "d").unwrap();
        std::fs::write(d.join("x.delta"), "").unwrap();
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "p1".into(), dir: root.join("w") };
        let h = Store::new(root.clone()).history(&page);
        assert_eq!(h.iter().map(|e| (e.id.as_str(), e.at, e.bytes)).collect::<Vec<_>>(), vec![("psd@200@ana@clean.psd", 200, 5), ("psd@100@ana@lang_es.psd", 100, 1)]);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
