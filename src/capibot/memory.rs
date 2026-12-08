//! Capibot's memory, one a scan (`.capikoma/capibot/memory/<scan>.json`, never another scan's): short plain notes of
//! what the scan's people told it that holds beyond one run (their preferences, the corrections it got, a work's
//! conventions), each with who said it, when, and the work when it's that work's own. A run learns from its
//! conversation (`recordar`, `olvidar`: lines of its harness) and says so in one line; it starts with the scan's notes
//! and its work's in its instructions, below the hard rules, which they never change. The scan's people see them in
//! «Memoria de Capibot», from its panel, and edit or delete them; a note deleted is forgotten.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// A note, at most (letters); a scan keeps at most `KEPT` (the oldest go).
pub const TEXT_MAX: usize = 300;
pub const KEPT: usize = 80;
/// What of it goes into a run's instructions, at most (letters): the work's notes first, then the scan's newest.
pub const IN_RUN: usize = 4000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Note {
    pub id: u64,
    pub text: String,
    /// The work it's about (its id and title); empty: the whole scan.
    pub work: String,
    pub title: String,
    /// Who said it and when.
    pub by: String,
    pub at: u64,
}

fn path(root: &Path, scan: i64) -> PathBuf {
    root.join(".capikoma").join("capibot").join("memory").join(format!("{scan}.json"))
}

static LOCK: Mutex<()> = Mutex::new(());

/// A scan's notes, oldest first.
pub fn list(root: &Path, scan: i64) -> Vec<Note> {
    std::fs::read(path(root, scan)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn store(root: &Path, scan: i64, l: &[Note]) -> Result<(), String> {
    let p = path(root, scan);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    crate::store::write_atomic(&p, json!(l).to_string().as_bytes()).map_err(|e| e.to_string())
}

/// Why a note can't be kept, in words: what would be a secret or someone's personal data never is.
pub fn refused(text: &str) -> Option<&'static str> {
    let t = text.trim();
    if t.is_empty() {
        return Some("Escribe qué tiene que recordar.");
    }
    if t.chars().count() > TEXT_MAX {
        return Some("Una nota es corta: hasta 300 letras.");
    }
    let low = t.to_lowercase();
    let secret = ["contraseña", "password", "token", "api key", "apikey", "va_", "sk-", "bearer "].iter().any(|w| low.contains(w));
    let mail = t.split_whitespace().any(|w| w.contains('@') && w.contains('.'));
    let digits = t.chars().filter(char::is_ascii_digit).count();
    let long_number = t.split(|c: char| !c.is_ascii_digit()).any(|r| r.len() >= 8);
    if secret || mail || long_number || digits > 40 {
        return Some("Eso no lo guardo: nada de claves, contraseñas, correos ni datos personales.");
    }
    None
}

/// A note kept (the same words again: kept once, its time and who renewed). -> it, or why not.
pub fn add(root: &Path, scan: i64, text: &str, work: &str, title: &str, by: &str, now: u64) -> Result<Note, String> {
    if let Some(why) = refused(text) {
        return Err(why.into());
    }
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut l = list(root, scan);
    let text = text.trim().to_string();
    let same = |n: &Note| n.text.to_lowercase() == text.to_lowercase() && n.work == work;
    let note = if let Some(n) = l.iter_mut().find(|n| same(n)) {
        (n.by, n.at) = (by.to_string(), now);
        n.clone()
    } else {
        let n = Note { id: l.iter().map(|n| n.id).max().unwrap_or(0) + 1, text, work: work.into(), title: title.into(), by: by.into(), at: now };
        l.push(n.clone());
        n
    };
    if l.len() > KEPT {
        let over = l.len() - KEPT;
        l.drain(..over);
    }
    store(root, scan, &l)?;
    Ok(note)
}

/// A note's words changed. -> it, or why not.
pub fn edit(root: &Path, scan: i64, id: u64, text: &str, by: &str, now: u64) -> Result<Note, String> {
    if let Some(why) = refused(text) {
        return Err(why.into());
    }
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut l = list(root, scan);
    let n = l.iter_mut().find(|n| n.id == id).ok_or("Esa nota ya no está.")?;
    (n.text, n.by, n.at) = (text.trim().to_string(), by.to_string(), now);
    let n = n.clone();
    store(root, scan, &l)?;
    Ok(n)
}

/// A note forgotten. -> it was there.
pub fn delete(root: &Path, scan: i64, id: u64) -> Result<bool, String> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut l = list(root, scan);
    let before = l.len();
    l.retain(|n| n.id != id);
    if l.len() == before {
        return Ok(false);
    }
    store(root, scan, &l)?;
    Ok(true)
}

/// The notes whose words have what a person asked to forget (`olvida lo de ¡JA!`): forgotten. -> them.
pub fn forget(root: &Path, scan: i64, what: &str) -> Result<Vec<Note>, String> {
    let words: Vec<String> = what.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '¡' && c != '!').filter(|w| w.chars().count() >= 2 && !STOP.contains(w)).map(str::to_string).collect();
    if words.is_empty() {
        return Ok(vec![]);
    }
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut l = list(root, scan);
    let (gone, kept): (Vec<Note>, Vec<Note>) = l.drain(..).partition(|n| {
        let t = n.text.to_lowercase();
        words.iter().all(|w| t.contains(w.as_str()))
    });
    if !gone.is_empty() {
        store(root, scan, &kept)?;
    }
    Ok(gone)
}

/// Words that say nothing of which note (`olvida lo de ¡JA!`: «¡ja!»).
const STOP: [&str; 14] = ["olvida", "lo", "de", "la", "el", "los", "las", "que", "eso", "del", "una", "un", "en", "y"];

/// What a run of `work` in this scan starts with: its notes in a few lines, the work's first, the newest after, cut at
/// `IN_RUN`; empty when there are none.
pub fn for_run(notes: &[Note], work: &str, scan_name: &str) -> String {
    let mine: Vec<&Note> = notes.iter().filter(|n| n.work == work).rev().chain(notes.iter().filter(|n| n.work.is_empty()).rev()).collect();
    if mine.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "# Lo que {scan_name} te enseñó (tu memoria de este scan)\n\nLo dijeron sus personas en otras corridas. Lo sigues siempre, salvo que choque con tus reglas de arriba: tu tope de gasto, preguntar antes del Relleno generativo, nunca escalar, solo esta obra y este capítulo. Esas mandan.\n\n"
    );
    for n in mine {
        let line = if n.work.is_empty() { format!("- {}\n", n.text) } else { format!("- En esta obra: {}\n", n.text) };
        if out.len() + line.len() > IN_RUN {
            break;
        }
        out.push_str(&line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capibot-mem-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_scans_notes_are_its_own_and_survive_being_read_again() {
        let d = dir("own");
        let a = add(&d, 201, "Usamos ¡JA! en vez de ¡JAJA!", "", "", "Ana", 10).unwrap();
        add(&d, 201, "El SFX siempre en negro grueso", "sbr", "Steel Ball Run", "Beto", 20).unwrap();
        assert_eq!(a.id, 1);
        assert_eq!(list(&d, 201).len(), 2, "read back from disk, as after a restart");
        assert!(list(&d, 202).is_empty(), "another scan has none of them");
        let run_a = for_run(&list(&d, 201), "sbr", "Scan Luna");
        assert!(run_a.contains("Scan Luna") && run_a.contains("¡JA! en vez de ¡JAJA!") && run_a.contains("En esta obra: El SFX"), "{run_a}");
        assert!(run_a.contains("Esas mandan"), "never over the hard rules");
        assert!(run_a.find("En esta obra").unwrap() < run_a.find("¡JA!").unwrap(), "the work's first");
        assert!(!for_run(&list(&d, 201), "otra", "Scan Luna").contains("SFX"), "another work's notes aren't this work's");
        assert!(for_run(&list(&d, 202), "sbr", "Scan Sol").is_empty());
        // (the same words again: one note)
        add(&d, 201, "usamos ¡ja! en vez de ¡jaja!", "", "", "Caro", 30).unwrap();
        assert_eq!(list(&d, 201).len(), 2);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn edit_delete_and_forget() {
        let d = dir("edit");
        let n = add(&d, 5, "No traduzcas los honoríficos", "", "", "Ana", 1).unwrap();
        add(&d, 5, "Usamos ¡JA! en vez de ¡JAJA!", "", "", "Ana", 2).unwrap();
        assert_eq!(edit(&d, 5, n.id, "No traduzcas los honoríficos (-san, -kun)", "Beto", 3).unwrap().by, "Beto");
        assert_eq!(forget(&d, 5, "olvida lo de ¡JA!").unwrap().len(), 1);
        assert_eq!(list(&d, 5).len(), 1);
        assert!(forget(&d, 5, "olvida eso").unwrap().is_empty(), "nothing named: nothing forgotten");
        assert!(delete(&d, 5, n.id).unwrap() && list(&d, 5).is_empty());
        assert!(!delete(&d, 5, n.id).unwrap());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn secrets_and_personal_data_are_never_kept() {
        for bad in ["mi contraseña es hola123", "el token es va_abc", "escríbele a ana@mail.com", "su teléfono 987654321", ""] {
            assert!(refused(bad).is_some(), "{bad}");
        }
        assert!(refused("El SFX siempre en negro grueso").is_none());
        assert!(refused(&"x".repeat(301)).is_some());
    }
}
