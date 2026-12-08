//! Capibot's conversation: one per run, kept on disk beside its trace (`.capikoma/capibot/<run>.chat.json`), so a
//! restart keeps it and the next person to open the panel reads it whole. Every message says who wrote it and when:
//! Capibot's words as it works and its answers, the people's words (which reach the run between its turns), its
//! questions with their options and whoever answered, and the run's own notes (it started, it was stopped, it ended).
//! What a run starts and ends with is capibot.rs's; this is the list, the typing limit and what a run would do.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// A person's message, at most (letters).
pub const TEXT_MAX: usize = 1000;
/// A person's messages to one run: at most `BURST` in `BURST_MS`.
pub const BURST: usize = 5;
pub const BURST_MS: u64 = 30_000;
/// A conversation keeps at most this many messages (the oldest of Capibot's go first).
pub const KEPT: usize = 600;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Said {
    pub id: u64,
    pub at: u64,
    /// capibot | person | ask | note
    pub kind: String,
    /// Who wrote it, as the screens name them, and a person's picture.
    pub who: String,
    #[serde(rename = "imageUrl", skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    pub text: String,
    /// The page it's about, when it says one.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub page: String,
    /// A question: {id, options, cautious, until} and, answered, {choice, by}.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ask: Option<Value>,
    /// «Lo recordaré…»: the memory note it kept (its id), what Ver opens and Deshacer deletes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<u64>,
}

fn path(root: &Path, run: u64) -> PathBuf {
    root.join(".capikoma").join("capibot").join(format!("{run}.chat.json"))
}

fn cache() -> &'static Mutex<HashMap<u64, Vec<Said>>> {
    static C: OnceLock<Mutex<HashMap<u64, Vec<Said>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn read(root: &Path, run: u64) -> Vec<Said> {
    std::fs::read(path(root, run)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn with<T>(root: &Path, run: u64, f: impl FnOnce(&mut Vec<Said>) -> T) -> T {
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if !c.contains_key(&run) {
        // (a few runs kept in memory: the panel of an old one reads it from disk)
        if c.len() > 40 {
            c.clear();
        }
        c.insert(run, read(root, run));
    }
    let l = c.get_mut(&run).expect("just put");
    let before = l.clone();
    let out = f(l);
    if *l != before {
        let p = path(root, run);
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Err(e) = crate::store::write_atomic(&p, json!(l).to_string().as_bytes()) {
            tracing::warn!("capibot {run}: keeping its conversation: {e}");
        }
    }
    out
}

/// The conversation of a run, in order.
pub fn all(root: &Path, run: u64) -> Vec<Said> {
    with(root, run, |l| l.clone())
}

/// A message added to a run's conversation (its id and time given here). -> it.
pub fn add(root: &Path, run: u64, mut s: Said, now: u64) -> Said {
    with(root, run, |l| {
        s.id = l.iter().map(|x| x.id).max().unwrap_or(0) + 1;
        s.at = now;
        s.text = s.text.trim().chars().take(4000).collect();
        l.push(s.clone());
        if l.len() > KEPT {
            if let Some(i) = l.iter().position(|x| x.kind == "capibot" || x.kind == "note") {
                l.remove(i);
            }
        }
        s
    })
}

/// A question of the run's answered: its message says the choice and who. -> the message, changed.
pub fn answered(root: &Path, run: u64, ask: u64, choice: usize, by: &str) -> Option<Said> {
    with(root, run, |l| {
        let s = l.iter_mut().find(|s| s.ask.as_ref().is_some_and(|a| a["id"].as_u64() == Some(ask)))?;
        let a = s.ask.as_mut()?;
        a["choice"] = json!(choice);
        a["by"] = json!(by);
        Some(s.clone())
    })
}

/// Whether one more message of a person's goes now, by the times of their last ones (kept here, the old ones let go).
/// -> why not, in words.
pub fn burst_ok(times: &mut Vec<u64>, now: u64) -> Result<(), String> {
    times.retain(|t| now.saturating_sub(*t) < BURST_MS);
    if times.len() >= BURST {
        let wait = (BURST_MS - now.saturating_sub(times[0])).div_ceil(1000).max(1);
        return Err(format!(
            "Más despacio: van {BURST} mensajes en {} segundos. Escribe de nuevo en {wait} s.",
            BURST_MS / 1000
        ));
    }
    times.push(now);
    Ok(())
}

/// The people's typing, per person and run.
pub fn bursts() -> &'static Mutex<HashMap<(String, u64), Vec<u64>>> {
    static B: OnceLock<Mutex<HashMap<(String, u64), Vec<u64>>>> = OnceLock::new();
    B.get_or_init(Default::default)
}

// ---- what a run would do on its pages, measured from their state

/// Where a page stands for a run of `parte`, from agentapi's page state (guion, guion_written, typed, cleaned,
/// waiting_lama, reviewed): done | lama | fresh | noscript | unclean | untyped | fix | unreviewed.
pub fn bucket(s: &Value, parte: &str) -> &'static str {
    let n = |k: &str| s[k].as_u64().unwrap_or(0);
    let (guion, typed, cleaned, waiting) = (n("guion"), n("typed"), n("cleaned"), n("waiting_lama"));
    let written = s["guion_written"] == true;
    let verdict = s["reviewed"].as_str();
    let has_script = written || guion > 0;
    // (a page whose guion says it has no letters has nothing to clean or letter)
    let empty = written && guion == 0;
    let clean_ok = empty || cleaned > 0;
    let typed_ok = empty || (guion > 0 && typed >= guion);
    if parte == "revision" {
        return if verdict == Some("bueno") { "done" } else { "unreviewed" };
    }
    // (reviewed bueno: finished, what Manga LaMa still has to redraw included)
    if verdict == Some("bueno") && parte != "limpieza" {
        return "done";
    }
    if waiting > 0 {
        return "lama";
    }
    match parte {
        "limpieza" => {
            if clean_ok {
                "done"
            } else {
                "unclean"
            }
        }
        "tipeo" => {
            if verdict == Some("bueno") || (typed_ok && verdict.is_none()) {
                "done"
            } else if !has_script {
                if typed == 0 { "fresh" } else { "noscript" }
            } else if !typed_ok {
                "untyped"
            } else {
                "fix"
            }
        }
        _ => {
            if verdict == Some("bueno") {
                "done"
            } else if !has_script && typed == 0 && cleaned == 0 {
                "fresh"
            } else if !has_script {
                "noscript"
            } else if !clean_ok {
                "unclean"
            } else if !typed_ok {
                "untyped"
            } else if verdict.is_some() {
                "fix"
            } else {
                "unreviewed"
            }
        }
    }
}

/// The buckets in the order they're said, with their words.
const SAID: [(&str, &str); 8] = [
    ("fresh", "sin empezar"),
    ("noscript", "sin guion"),
    ("unclean", "sin limpiar"),
    ("untyped", "sin letrear"),
    ("fix", "con problemas en la revisión"),
    ("unreviewed", "sin revisar"),
    ("lama", "esperando a Manga LaMa"),
    ("done", "ya terminadas"),
];

/// What a run would do on these pages: each page's bucket, how many of each, how many it would work on, in words.
pub fn plan(states: &[(String, Value)], parte: &str) -> Value {
    let pages: Vec<(String, &'static str)> = states.iter().map(|(pg, s)| (pg.clone(), bucket(s, parte))).collect();
    let mut count: Vec<(&str, &str, usize)> = SAID.iter().map(|(k, w)| (*k, *w, pages.iter().filter(|p| p.1 == *k).count())).filter(|c| c.2 > 0).collect();
    let todo = pages.iter().filter(|p| p.1 != "done" && p.1 != "lama").count();
    // (the first count names the pages; one page alone, one)
    let mut parts = vec![];
    for (i, (k, w, n)) in count.iter_mut().enumerate() {
        let w = if *k == "done" && *n == 1 { "ya terminada" } else { w };
        let w = if *k == "lama" && *n > 1 { "esperando a Manga LaMa" } else { w };
        parts.push(if i == 0 { format!("{n} {} {w}", if *n == 1 { "página" } else { "páginas" }) } else { format!("{n} {w}") });
    }
    let total = pages.len();
    let said = if todo > 0 || total == 0 {
        join_es(&parts)
    } else if pages.iter().all(|p| p.1 == "done") {
        if total == 1 { "La página ya está terminada.".to_string() } else { format!("Las {total} páginas ya están terminadas.") }
    } else {
        format!("No queda nada que Capibot pueda hacer: {}.", join_es(&parts))
    };
    json!({"pages": pages.iter().map(|(p, b)| json!({"page": p, "state": b})).collect::<Vec<_>>(), "todo": todo, "total": total, "said": said,
           "counts": count.iter().map(|(k, _, n)| (k.to_string(), json!(n))).collect::<serde_json::Map<_, _>>()})
}

/// `a, b y c`.
fn join_es(l: &[String]) -> String {
    match l {
        [] => String::new(),
        [a] => a.clone(),
        [rest @ .., last] => format!("{} y {last}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(guion: u64, written: bool, typed: u64, cleaned: u64, waiting: u64, verdict: Option<&str>) -> Value {
        json!({"guion": guion, "guion_written": written, "typed": typed, "cleaned": cleaned, "waiting_lama": waiting, "reviewed": verdict})
    }

    #[test]
    fn what_a_run_would_do_is_measured_from_each_pages_state() {
        assert_eq!(bucket(&st(0, false, 0, 0, 0, None), "todo"), "fresh");
        assert_eq!(bucket(&st(0, false, 0, 3, 0, None), "todo"), "noscript");
        assert_eq!(bucket(&st(5, true, 0, 0, 0, None), "todo"), "unclean");
        assert_eq!(bucket(&st(5, true, 2, 4, 0, None), "todo"), "untyped");
        assert_eq!(bucket(&st(5, true, 5, 4, 0, Some("no")), "todo"), "fix");
        assert_eq!(bucket(&st(5, true, 5, 4, 0, None), "todo"), "unreviewed");
        assert_eq!(bucket(&st(5, true, 5, 4, 0, Some("bueno")), "todo"), "done");
        assert_eq!(bucket(&st(5, true, 5, 4, 2, None), "todo"), "lama");
        assert_eq!(bucket(&st(0, true, 0, 0, 0, None), "todo"), "unreviewed", "nothing to letter: only its review is left");
        assert_eq!(bucket(&st(5, true, 0, 0, 0, None), "tipeo"), "untyped");
        assert_eq!(bucket(&st(5, true, 5, 0, 0, None), "tipeo"), "done", "typing alone doesn't need the clean");
        assert_eq!(bucket(&st(5, true, 5, 0, 0, None), "limpieza"), "unclean");
        assert_eq!(bucket(&st(0, false, 0, 2, 0, None), "limpieza"), "done");
        assert_eq!(bucket(&st(5, true, 5, 4, 0, Some("bueno")), "revision"), "done");
        assert_eq!(bucket(&st(5, true, 5, 4, 0, None), "revision"), "unreviewed");
    }

    #[test]
    fn the_plan_says_it_in_one_line_and_when_nothing_is_left() {
        let pages = |l: &[Value]| l.iter().enumerate().map(|(i, s)| (format!("p{:03}", i + 1), s.clone())).collect::<Vec<_>>();
        let mut l = vec![st(0, false, 0, 0, 0, None); 3];
        l.extend(vec![st(0, false, 0, 3, 0, None); 5]);
        l.extend(vec![st(5, true, 5, 4, 0, Some("bueno")); 12]);
        let p = plan(&pages(&l), "todo");
        assert_eq!(p["said"], "3 páginas sin empezar, 5 sin guion y 12 ya terminadas");
        assert_eq!((p["todo"].as_u64(), p["total"].as_u64(), p["counts"]["done"].as_u64()), (Some(8), Some(20), Some(12)));
        assert_eq!(p["pages"][0], json!({"page": "p001", "state": "fresh"}));
        let done = plan(&pages(&vec![st(5, true, 5, 4, 0, Some("bueno")); 20]), "todo");
        assert_eq!((done["said"].as_str(), done["todo"].as_u64()), (Some("Las 20 páginas ya están terminadas."), Some(0)));
        let one = plan(&pages(&[st(5, true, 5, 4, 0, Some("bueno"))]), "todo");
        assert_eq!(one["said"], "La página ya está terminada.");
        let lama = plan(&pages(&[st(5, true, 5, 4, 0, Some("bueno")), st(5, true, 5, 4, 2, None)]), "todo");
        assert_eq!((lama["said"].as_str(), lama["todo"].as_u64()), (Some("No queda nada que Capibot pueda hacer: 1 página esperando a Manga LaMa y 1 ya terminada."), Some(0)));
        let review = plan(&pages(&vec![st(5, true, 5, 4, 0, Some("bueno")); 20]), "revision");
        assert_eq!(review["todo"], 0, "a chapter all bueno has nothing left to review either");
        for p in [&p, &done, &lama] {
            let s = p["said"].as_str().unwrap();
            assert!(!s.contains('—') && !s.contains(" - "), "{s}");
        }
    }

    #[test]
    fn a_person_cant_burst_and_is_told_why() {
        let mut t = vec![];
        for i in 0..BURST as u64 {
            assert!(burst_ok(&mut t, 1000 + i * 100).is_ok());
        }
        let e = burst_ok(&mut t, 2000).unwrap_err();
        assert!(e.contains("Más despacio") && e.contains("30 segundos") && e.contains("29 s"), "{e}");
        assert!(burst_ok(&mut t, 1000 + BURST_MS).is_ok(), "the first one let go: one more goes");
    }

    #[test]
    fn the_conversation_is_kept_on_disk_and_read_back() {
        let dir = std::env::temp_dir().join(format!("capibot-chat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let a = add(&dir, 9, Said { kind: "person".into(), who: "Ana".into(), text: " ¿cuánto llevas? ".into(), ..Said::default() }, 10);
        let q = add(&dir, 9, Said { kind: "ask".into(), who: "Capibot".into(), text: "¿Relleno?".into(), ask: Some(json!({"id": 77, "options": ["Sí", "No"], "cautious": 1})), ..Said::default() }, 20);
        assert_eq!((a.id, a.text.as_str(), q.id), (1, "¿cuánto llevas?", 2));
        let got = answered(&dir, 9, 77, 0, "Ana").unwrap();
        assert_eq!((got.ask.as_ref().unwrap()["choice"].as_u64(), got.ask.as_ref().unwrap()["by"].as_str()), (Some(0), Some("Ana")));
        // (a restart: nothing in memory, all of it from disk)
        cache().lock().unwrap().clear();
        let back = all(&dir, 9);
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].ask.as_ref().unwrap()["by"], "Ana");
        assert!(all(&dir, 10).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}
