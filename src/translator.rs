//! What the chapter translator (agentapi/translate.rs, pipeline/psd/translate.py) keeps in a work, to learn from the
//! people who correct it:
//!
//! - `<work>/.capikoma/translate/<ch>/<pg>.<lang>.json`: what it wrote last on that page, entry by entry (the guion
//!   entry's id, the item, the raw's words, who speaks to whom, its text).
//! - `<work>/.capikoma/translate/corrections.jsonl`: each time someone else (a person, another agent) gives one of
//!   those entries other words, in the guion or in the lettered text: the raw, the translator's text, the final one,
//!   who, when. The latest of an entry is the one that counts. The work's corrections go into every later run (the
//!   most relevant first, `CORRECTIONS_SENT`).
//! - `<work>/.capikoma/translate/suggestions.json`: what the owner said of each suggestion made from them. What
//!   repeats (a name or a term changed the same way twice or more, a pair's tú or usted changed) is suggested for the
//!   work's Reglas (glossary, voices) and only goes in when the owner accepts it, through the rules form
//!   (rulesform.rs): the glossary never changes by itself.

use crate::library::Page;
use crate::store::{now_ms, write_atomic};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// The translator's `by` starts so (`agente:Traductor (claude-sonnet-5-5)`): an agent's, so its words aren't a person's.
pub const BY: &str = "agente:Traductor";

pub fn is_translator(by: &str) -> bool {
    by.starts_with(BY)
}

pub fn by_of(model: &str) -> String {
    format!("{BY} ({model})")
}

/// The corrections a run reads, at most.
pub const CORRECTIONS_SENT: usize = 30;

/// One entry as the translator wrote it.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Wrote {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<u64>,
    #[serde(default)]
    pub source: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub who: String,
    pub text: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Record {
    pub by: String,
    pub at: u64,
    pub entries: Vec<Wrote>,
}

/// A correction, as corrections.jsonl keeps it.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Correction {
    pub at: u64,
    pub ch: String,
    pub page: String,
    pub lang: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<u64>,
    pub source: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub who: String,
    /// The translator's text.
    pub was: String,
    /// The final one.
    pub now: String,
    pub by: String,
}

fn dir(work: &Path) -> PathBuf {
    work.join(".capikoma").join("translate")
}

fn record_path(page: &Page, lang: &str) -> PathBuf {
    dir(&page.dir).join(&page.chapter).join(format!("{}.{lang}.json", page.page))
}

fn corrections_path(work: &Path) -> PathBuf {
    dir(work).join("corrections.jsonl")
}

pub fn record(page: &Page, lang: &str) -> Option<Record> {
    std::fs::read(record_path(page, lang)).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// Words compared without case, spaces or how the lines break.
fn same(a: &str, b: &str) -> bool {
    let k = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_uppercase();
    k(a) == k(b)
}

/// What the translator just wrote on a page (`entries` its own answer, `[{n, text, source, who}]` in the guion's
/// order), kept by the guion entries' ids it got: each in order, an entry pinned to an item by that item.
pub fn remember(page: &Page, lang: &str, stored: &crate::script::Stored, entries: &[Value], by: &str) -> anyhow::Result<()> {
    let mut out = vec![];
    for (k, e) in stored.entries.iter().enumerate() {
        let theirs = e.item.and_then(|n| entries.iter().find(|x| x["n"].as_u64() == Some(n))).or_else(|| entries.get(k).filter(|x| same(x["text"].as_str().unwrap_or(""), &e.text)));
        let Some(x) = theirs else { continue };
        out.push(Wrote {
            id: e.id.clone(),
            item: e.item,
            source: x["source"].as_str().unwrap_or("").to_string(),
            who: x["who"].as_str().unwrap_or("").to_string(),
            text: e.text.clone(),
        });
    }
    let p = record_path(page, lang);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    write_atomic(&p, &serde_json::to_vec_pretty(&Record { by: by.to_string(), at: now_ms(), entries: out })?)
}

/// Every correction of the work, the latest of each entry, those that still differ from the translator's text.
pub fn corrections(work: &Path) -> Vec<Correction> {
    let text = std::fs::read_to_string(corrections_path(work)).unwrap_or_default();
    let mut last: BTreeMap<(String, String, String, String), Correction> = BTreeMap::new();
    for c in text.lines().filter_map(|l| serde_json::from_str::<Correction>(l).ok()) {
        last.insert((c.ch.clone(), c.page.clone(), c.lang.clone(), c.id.clone()), c);
    }
    let mut out: Vec<Correction> = last.into_values().filter(|c| !same(&c.was, &c.now)).collect();
    out.sort_by_key(|c| std::cmp::Reverse(c.at));
    out
}

/// A write of a page's guion by someone (`by`), or a lettered text's new words (`layer_words`: entry id, words): the
/// entries the translator wrote that now say other words become corrections. The translator's own writes are not.
pub fn seen(page: &Page, lang: &str, stored: &crate::script::Stored, by: &str, layer_words: &[(String, String)]) {
    if is_translator(by) {
        return;
    }
    let Some(rec) = record(page, lang) else { return };
    let before = corrections(&page.dir);
    let mut rows = vec![];
    for e in &stored.entries {
        let Some(w) = rec.entries.iter().find(|w| w.id == e.id) else { continue };
        let now = layer_words.iter().find(|(id, _)| *id == e.id).map_or(e.text.as_str(), |(_, t)| t.as_str());
        let last = before.iter().find(|c| c.ch == page.chapter && c.page == page.page && c.lang == lang && c.id == e.id).map(|c| c.now.as_str());
        // (said once per change: the same words again add nothing; back to the translator's own: no longer a correction)
        if last.is_some_and(|l| same(l, now)) || (last.is_none() && same(&w.text, now)) {
            continue;
        }
        rows.push(Correction {
            at: now_ms(),
            ch: page.chapter.clone(),
            page: page.page.clone(),
            lang: lang.to_string(),
            id: e.id.clone(),
            item: w.item,
            source: w.source.clone(),
            who: w.who.clone(),
            was: w.text.clone(),
            now: now.split_whitespace().collect::<Vec<_>>().join(" "),
            by: by.to_string(),
        });
    }
    if rows.is_empty() {
        return;
    }
    let p = corrections_path(&page.dir);
    let add = || -> anyhow::Result<()> {
        use std::io::Write;
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p)?;
        for r in &rows {
            writeln!(f, "{}", serde_json::to_string(r)?)?;
        }
        Ok(())
    };
    if let Err(e) = add() {
        tracing::warn!("translator: corrections of {}: {e}", page.key());
    }
}

fn words_upper(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-').filter(|w| !w.is_empty()).map(str::to_uppercase).collect()
}

/// The corrections a run reads: those whose raw words the chapter has most of, then the newest; `CORRECTIONS_SENT` at most.
pub fn relevant(work: &Path, langs: &[String], chapter_words: &str) -> Vec<Value> {
    let words: HashSet<String> = words_upper(chapter_words).into_iter().filter(|w| w.chars().count() >= 3).collect();
    let mut all: Vec<(usize, Correction)> = corrections(work)
        .into_iter()
        .filter(|c| langs.contains(&c.lang))
        .map(|c| (words_upper(&c.source).iter().filter(|w| words.contains(*w)).count(), c))
        .collect();
    all.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.at.cmp(&a.1.at)));
    all.into_iter().take(CORRECTIONS_SENT).map(|(_, c)| json!({"source": c.source, "was": c.was, "now": c.now, "lang": c.lang, "who": c.who})).collect()
}

/// The spans of words `was` → `now` changed (a word-level diff), each side non-empty.
fn changed_spans(was: &str, now: &str) -> Vec<(String, String)> {
    let (a, b) = (words_upper(was), words_upper(now));
    let (n, m) = (a.len(), b.len());
    let mut l = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            l[i][j] = if a[i] == b[j] { l[i + 1][j + 1] + 1 } else { l[i + 1][j].max(l[i][j + 1]) };
        }
    }
    let (mut i, mut j, mut out) = (0, 0, vec![]);
    let (mut da, mut db) = (vec![], vec![]);
    let flush = |da: &mut Vec<String>, db: &mut Vec<String>, out: &mut Vec<(String, String)>| {
        if !da.is_empty() && !db.is_empty() {
            out.push((da.join(" "), db.join(" ")));
        }
        da.clear();
        db.clear();
    };
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] {
            flush(&mut da, &mut db, &mut out);
            i += 1;
            j += 1;
        } else if j < m && (i == n || l[i][j + 1] >= l[i + 1][j]) {
            db.push(b[j].clone());
            j += 1;
        } else {
            da.push(a[i].clone());
            i += 1;
        }
    }
    flush(&mut da, &mut db, &mut out);
    out
}

/// usted or tú, by the words a text says to someone (only the sure ones: USTED, USTEDES, TÚ, CONTIGO).
fn register(text: &str) -> Option<&'static str> {
    let w = words_upper(text);
    if w.iter().any(|w| w == "USTED" || w == "USTEDES") {
        Some("usted")
    } else if w.iter().any(|w| w == "TÚ" || w == "CONTIGO") {
        Some("tú")
    } else {
        None
    }
}

/// The longest run of words every source has (its common words at the ends left out), if it says something.
fn shared_run(sources: &[Vec<String>]) -> Option<String> {
    let first = sources.first()?;
    let mut best: &[String] = &[];
    for i in 0..first.len() {
        for j in (i + 1..=first.len()).rev() {
            let run = &first[i..j];
            if run.len() > best.len() && sources[1..].iter().all(|s| s.windows(run.len()).any(|w| w == run)) {
                best = run;
                break;
            }
        }
    }
    let mut run = best.to_vec();
    while run.first().is_some_and(|w| COMMON.contains(&w.as_str()) || w.chars().count() < 3) {
        run.remove(0);
    }
    while run.last().is_some_and(|w| COMMON.contains(&w.as_str()) || w.chars().count() < 3) {
        run.pop();
    }
    (!run.is_empty()).then(|| run.join(" "))
}

const COMMON: &[&str] = &["THE", "AND", "YOU", "ARE", "THIS", "THAT", "WITH", "FOR", "WHAT", "HAVE", "NOT", "BUT", "WAS", "HIS", "HER", "ITS", "YOUR", "FROM", "ALL", "CAN", "DON'T", "I'M", "IT'S"];

#[derive(Serialize, Deserialize, Default)]
struct Said {
    #[serde(default)]
    said: BTreeMap<String, String>,
}

fn said_path(work: &Path) -> PathBuf {
    dir(work).join("suggestions.json")
}

fn said(work: &Path) -> Said {
    std::fs::read(said_path(work)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn id_of(v: &Value) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.to_string().hash(&mut h);
    format!("s{:x}", h.finish())
}

/// What the work's corrections suggest for its Reglas, not said yet by the owner and not in the rules already:
/// `[{id, kind: glossary|voice, term|voice, count, examples, change: {path, was, now}}]`. `change` is the rules form's own
/// change (`PUT api/project/rules {"changes":[change]}`); accepting writes it, rejecting hides the suggestion.
pub fn suggestions(work: &Path, rules: &Value) -> Vec<Value> {
    let all = corrections(work);
    let gone = said(work).said;
    let glosario = rules["glosario"].clone();
    let voces = rules["voces"].clone();
    let have_term = |o: &str, t: &str| glosario.as_array().into_iter().flatten().any(|g| g["original"].as_str().is_some_and(|x| same(x, o)) && (g["traduccion"].as_str().is_some_and(|x| same(x, t)) || g["traduccion"].as_object().is_some_and(|m| m.values().any(|x| x.as_str().is_some_and(|x| same(x, t))))));
    let mut out = vec![];
    // (a term: the same words changed the same way in two entries or more)
    let mut by_change: BTreeMap<(String, String), Vec<&Correction>> = BTreeMap::new();
    for c in all.iter().filter(|c| c.lang == "es") {
        for (a, b) in changed_spans(&c.was, &c.now) {
            if a.split(' ').count() <= 4 && b.split(' ').count() <= 4 {
                by_change.entry((a, b)).or_default().push(c);
            }
        }
    }
    for ((a, b), cs) in by_change {
        let entries: HashSet<(&str, &str, &str)> = cs.iter().map(|c| (c.ch.as_str(), c.page.as_str(), c.id.as_str())).collect();
        if entries.len() < 2 {
            continue;
        }
        // (the raw's words they share: a name kept as the raw has it, else the longest run of words every raw has)
        let sources: Vec<Vec<String>> = cs.iter().map(|c| words_upper(&c.source)).collect();
        let original = if sources.iter().all(|s| s.contains(&a)) { a.clone() } else { shared_run(&sources).unwrap_or_else(|| a.clone()) };
        if have_term(&original, &b) {
            continue;
        }
        let term = json!({"original": original, "traduccion": b, "contexto": format!("corregido {} veces (el traductor puso «{a}»)", entries.len())});
        let mut now = glosario.as_array().cloned().unwrap_or_default();
        now.push(term.clone());
        let id = id_of(&json!(["glossary", original, b]));
        if gone.contains_key(&id) {
            continue;
        }
        let examples: Vec<Value> = cs.iter().take(3).map(|c| json!({"page": format!("{}/{}", c.ch, c.page), "source": c.source, "was": c.was, "now": c.now})).collect();
        out.push(json!({"id": id, "kind": "glossary", "term": term, "count": entries.len(), "examples": examples,
            "change": {"path": "glosario", "was": glosario, "now": now}}));
    }
    // (a pair's register: what the person wrote says usted where the translator said tú, or the other way)
    let mut by_pair: BTreeMap<(String, String), Vec<&Correction>> = BTreeMap::new();
    for c in all.iter().filter(|c| c.lang == "es" && c.who.contains('>')) {
        let (was, now) = (register(&c.was), register(&c.now));
        if let Some(now) = now.filter(|n| was != Some(*n) && (was.is_some() || *n == "usted")) {
            by_pair.entry((c.who.clone(), now.to_string())).or_default().push(c);
        }
    }
    for ((who, trato), cs) in by_pair {
        let (speaker, to) = who.split_once('>').map(|(a, b)| (a.trim().to_string(), b.trim().to_string())).unwrap_or_default();
        if speaker.is_empty() {
            continue;
        }
        let said_trato = format!("{trato} con {to}");
        let known = voces.as_array().into_iter().flatten().any(|v| v["personaje"].as_str().is_some_and(|p| same(p, &speaker)) && v["trato"].as_str().is_some_and(|t| t.to_lowercase().contains(&said_trato.to_lowercase())));
        let id = id_of(&json!(["voice", speaker, to, trato]));
        if known || gone.contains_key(&id) {
            continue;
        }
        let voice = json!({"personaje": speaker, "como_habla": format!("trata de {trato} a {to}"), "trato": said_trato});
        let mut now = voces.as_array().cloned().unwrap_or_default();
        now.push(voice.clone());
        let examples: Vec<Value> = cs.iter().take(3).map(|c| json!({"page": format!("{}/{}", c.ch, c.page), "source": c.source, "was": c.was, "now": c.now})).collect();
        out.push(json!({"id": id, "kind": "voice", "voice": voice, "count": cs.len(), "examples": examples,
            "change": {"path": "voces", "was": voces, "now": now}}));
    }
    out
}

/// The owner's word on a suggestion, kept so it isn't suggested again.
pub fn say(work: &Path, id: &str, what: &str) -> anyhow::Result<()> {
    let mut s = said(work);
    s.said.insert(id.to_string(), what.to_string());
    let p = said_path(work);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    write_atomic(&p, &serde_json::to_vec_pretty(&s)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::script::{Entry, Stored};

    struct Tmp(PathBuf);

    impl Tmp {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn tmp() -> Tmp {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!("capikoma-translator-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }

    fn page(work: &Path, pg: &str) -> Page {
        Page { project: "w".into(), chapter: "c01".into(), page: pg.into(), dir: work.to_path_buf() }
    }

    fn stored(rows: &[(&str, Option<u64>, &str)]) -> Stored {
        Stored { entries: rows.iter().map(|(id, n, t)| Entry { id: id.to_string(), item: *n, text: t.to_string(), tag: "TEXTO".into(), ..Default::default() }).collect(), ..Default::default() }
    }

    #[test]
    fn a_change_by_anyone_else_is_kept_once_and_the_translators_own_never() {
        let tmp = tmp();
        let p = page(tmp.path(), "p001");
        let mine = stored(&[("e1", Some(1), "¡HERMANO!"), ("e2", Some(2), "¿QUÉ HACES?"), ("e3", None, ". . .")]);
        let said = vec![json!({"n": 1, "text": "¡HERMANO!", "source": "BROTHER!", "who": "Luna > Agni"}), json!({"n": 2, "text": "¿QUÉ HACES?", "source": "WHAT ARE YOU DOING?"}), json!({"n": null, "text": ". . .", "source": ". . ."})];
        remember(&p, "es", &mine, &said, &by_of("deepseek-flash")).unwrap();
        assert_eq!(record(&p, "es").unwrap().entries.len(), 3, "an extra too, by its order");
        // (the translator writing again: no correction)
        seen(&p, "es", &stored(&[("e1", Some(1), "¡HERMANITO!")]), &by_of("deepseek-flash"), &[]);
        assert!(corrections(tmp.path()).is_empty());
        let person = stored(&[("e1", Some(1), "¡HERMANITO!"), ("e2", Some(2), "¿QUÉ   HACES?"), ("e3", None, ". . .")]);
        seen(&p, "es", &person, "ana", &[]);
        seen(&p, "es", &person, "ana", &[]);
        let got = corrections(tmp.path());
        assert_eq!(got.len(), 1, "spaces aren't a change, the same words twice are one: {got:?}");
        assert_eq!((got[0].was.as_str(), got[0].now.as_str(), got[0].source.as_str(), got[0].who.as_str(), got[0].by.as_str()), ("¡HERMANO!", "¡HERMANITO!", "BROTHER!", "Luna > Agni", "ana"));
        // (the lettered text's words: the person's edit on the page)
        seen(&p, "es", &person, "ana", &[("e2".into(), "¿QUÉ\nESTÁS HACIENDO?".into())]);
        let got = corrections(tmp.path());
        assert_eq!(got.len(), 2);
        assert!(got.iter().any(|c| c.now == "¿QUÉ ESTÁS HACIENDO?" && c.was == "¿QUÉ HACES?"));
        // (back to the translator's words: no longer a correction)
        seen(&p, "es", &stored(&[("e1", Some(1), "¡HERMANO!")]), "ana", &[]);
        assert_eq!(corrections(tmp.path()).len(), 1);
    }

    #[test]
    fn the_most_relevant_corrections_first_and_bounded() {
        let tmp = tmp();
        let p = page(tmp.path(), "p001");
        let mut s = vec![];
        let mut said = vec![];
        for i in 0..40u64 {
            s.push((format!("e{i}"), Some(i + 1), format!("TEXTO {i}")));
            said.push(json!({"n": i + 1, "text": format!("TEXTO {i}"), "source": if i == 3 { "THE ICE WITCH".to_string() } else { format!("LINE {i}") }}));
        }
        let rows: Vec<(&str, Option<u64>, &str)> = s.iter().map(|(a, b, c)| (a.as_str(), *b, c.as_str())).collect();
        remember(&p, "es", &stored(&rows), &said, BY).unwrap();
        let changed: Vec<(String, Option<u64>, String)> = s.iter().map(|(a, b, c)| (a.clone(), *b, format!("{c} BIEN"))).collect();
        let rows: Vec<(&str, Option<u64>, &str)> = changed.iter().map(|(a, b, c)| (a.as_str(), *b, c.as_str())).collect();
        seen(&p, "es", &stored(&rows), "ana", &[]);
        let got = relevant(tmp.path(), &["es".into()], "### p001\n1: WHERE IS THE ICE WITCH?");
        assert_eq!(got.len(), CORRECTIONS_SENT);
        assert_eq!(got[0]["source"], "THE ICE WITCH");
        assert!(relevant(tmp.path(), &["pt".into()], "").is_empty(), "only the languages asked");
    }

    #[test]
    fn a_term_changed_twice_and_a_pairs_register_become_suggestions() {
        let tmp = tmp();
        for (pg, src, was, now, who) in [
            ("p001", "THE ICE WITCH IS HERE", "LA BRUJA DE HIELO ESTÁ AQUÍ", "LA HECHICERA DE HIELO ESTÁ AQUÍ", "Agni > Luna"),
            ("p002", "ICE WITCH!", "¡BRUJA DE HIELO!", "¡HECHICERA DE HIELO!", "Agni > Luna"),
            ("p003", "SIR, ARE YOU OK?", "SEÑOR, ¿TÚ ESTÁS BIEN?", "SEÑOR, ¿USTED ESTÁ BIEN?", "Agni > Doma"),
            ("p004", "FINE.", "BIEN.", "VALE.", "Doma > Agni"),
        ] {
            let p = page(tmp.path(), pg);
            remember(&p, "es", &stored(&[("e1", Some(1), was)]), &[json!({"n": 1, "text": was, "source": src, "who": who})], BY).unwrap();
            seen(&p, "es", &stored(&[("e1", Some(1), now)]), "ana", &[]);
        }
        let rules = json!({"glosario": [{"original": "AGNI", "traduccion": "AGNI"}], "voces": []});
        let got = suggestions(tmp.path(), &rules);
        assert_eq!(got.len(), 2, "{got:#?}");
        let g = got.iter().find(|s| s["kind"] == "glossary").unwrap();
        assert_eq!(g["term"]["original"], "ICE WITCH");
        assert_eq!(g["term"]["traduccion"], "HECHICERA");
        assert_eq!(g["count"], 2);
        assert_eq!(g["change"]["path"], "glosario");
        assert_eq!(g["change"]["was"], rules["glosario"]);
        assert_eq!(g["change"]["now"].as_array().unwrap().len(), 2);
        let v = got.iter().find(|s| s["kind"] == "voice").unwrap();
        assert_eq!(v["voice"]["personaje"], "Agni");
        assert_eq!(v["voice"]["trato"], "usted con Doma");
        assert_eq!(v["change"]["path"], "voces");
        // (rejected: never again; in the rules already: not suggested)
        say(tmp.path(), v["id"].as_str().unwrap(), "rejected").unwrap();
        let rules = json!({"glosario": [{"original": "ICE WITCH", "traduccion": {"es": "HECHICERA"}}], "voces": []});
        assert!(suggestions(tmp.path(), &rules).is_empty());
    }

    #[test]
    fn the_pages_before_read_as_lettered_where_they_are() {
        let tmp = tmp();
        let p = page(tmp.path(), "p001");
        let put = |rel: &str, v: Value| {
            let f = tmp.path().join(rel);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, v.to_string()).unwrap();
        };
        assert!(crate::script::lettered_words(&p, "es", &crate::liveops::LiveOps::new()).is_none(), "nothing yet");
        put(".capikoma/detect/c01/p001.order.json", json!({"items": [{"n": 1, "box": [0, 0, 10, 10]}, {"n": 2, "box": [0, 20, 10, 30]}]}));
        let s = stored(&[("e1", Some(1), "HOLA"), ("e2", Some(2), "¡OYE!")]);
        put(".capikoma/script/c01/p001.es.json", serde_json::to_value(&s).unwrap());
        let (text, lettered) = crate::script::lettered_words(&p, "es", &crate::liveops::LiveOps::new()).unwrap();
        assert_eq!((text.as_str(), lettered), ("1| TEXTO: HOLA\n\n2| TEXTO: ¡OYE!", false), "the guion where nothing is lettered");
        // (the person's edit on the page wins over the guion; a text no entry holds comes after)
        put(".capikoma/cache/layers/c01/p001.json", json!({"groups": {"lang_es": {"children": [
            {"kind": "Type", "name": "fragment_1_1", "text": "HOLA,\nAMIGO", "bounds": [0, 0, 10, 10]},
            {"kind": "Type", "name": "nota", "text": "UNA NOTA", "bounds": [0, 500, 10, 10]}]}}}));
        let (text, lettered) = crate::script::lettered_words(&p, "es", &crate::liveops::LiveOps::new()).unwrap();
        assert_eq!((text.as_str(), lettered), ("1| TEXTO: HOLA, AMIGO\n\n2| TEXTO: ¡OYE!\n\nTEXTO: UNA NOTA", true));
    }

    #[test]
    fn spans_of_a_word_diff() {
        let v = |s: &str| words_upper(s);
        assert_eq!(shared_run(&[v("ONLY OLD MAN VANA LEFT"), v("OLD MAN VANA...")]).as_deref(), Some("OLD MAN VANA"));
        assert_eq!(shared_run(&[v("THE END"), v("AT THE START")]), None, "only common words");
        assert_eq!(changed_spans("LA BRUJA DE HIELO", "LA HECHICERA DE HIELO"), vec![("BRUJA".to_string(), "HECHICERA".to_string())]);
        assert_eq!(changed_spans("HOLA", "HOLA, AMIGO"), vec![]);
        assert_eq!(register("¿USTED ESTÁ BIEN?"), Some("usted"));
        assert_eq!(register("¿Y TÚ?"), Some("tú"));
        assert_eq!(register("BIEN"), None);
    }
}
