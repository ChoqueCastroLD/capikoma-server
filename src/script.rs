//! A page's guion (the translation the typesetter letters from) and a work's tags (the style each entry takes).
//!
//! The guion is one text per page and language, in reading order, an entry per balloon or text (web/script.js reads
//! it the same: entries split by blank lines, `TAG:` first, `#` and `//` comments). Kept at
//! `<work>/.capikoma/script/<ch>/<pg>.<lang>.json` with its entries: each has an id that stays across edits, `n` (the
//! detected item it goes to: the k-th entry the k-th item to letter in reading order, or the item it was placed in),
//! and `layer` once placed (stored, or the item's `lang_<x>/fragment_<n>_1` when a tool lettered it). A placed layer
//! follows its entry's text (a `text` op with `guion: true`) until someone edits that layer's words: then the entry is
//! `edited` and shows `layer_text`.
//!
//! The guion is plain text anyone can cut, retype or paste from Word, so a link is never forgotten while its text is
//! on the page: an entry taken out leaves its link in `gone`, and each write reconciles the new entries against every
//! text that could be theirs (`reconcile`). A line taken out never touches the page.
//!
//! Tags: `<work>/.capikoma/tags.json`, the defaults (`DEFAULT_TAGS`) until someone saves them. They are the one source of how a
//! kind of text looks: a role's font is the font of the work's first tag with that role, TEXTO's when it has none (`role_fonts`).

use crate::library::Page;
use crate::store::{now_ms, write_atomic};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The tags a work starts with: name, the font role each letters as, its font (script.py DEFAULT_TAGS).
pub const DEFAULT_TAGS: [(&str, &str, &str); 8] = [
    ("TEXTO", "dialogue", "1. Diálogos Principales/NewWildWordsRoman.TTF"),
    ("GRITO", "shout", "Fuentes Para Manga & Comic/CC Wild Words Int Bold Italic.ttf"),
    ("NARRACION", "narration", "Fuentes Para Manga & Comic/CCMegaCityDowntown-Bold.ttf"),
    ("PENSAMIENTO", "thought", "Fuentes Para Manga & Comic/CC Wild Words Int Italic.ttf"),
    ("NOTA", "note", "Fuentes CON TILDE/Avenir Next Rounded W01 Bold.ttf"),
    ("SFX", "sound", "Fuentes CON TILDE/KGMissKindyMarker.ttf"),
    ("TITULO", "title", "Fuentes Para Manga & Comic/CCElephantmen-Regular.otf"),
    ("SISTEMA", "system", "Fuentes CON TILDE/Roboto-Medium.ttf"),
];

/// The roles a tag may letter as (letterfit's font roles).
pub const ROLES: [&str; 8] = ["dialogue", "shout", "narration", "thought", "note", "sound", "title", "system"];

/// The capital share of a letter's height at the work's fonts (pt from the raw's letter height).
const CAP_RATIO: f64 = 0.72;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Stroke {
    #[serde(default = "white")]
    pub color: String,
    #[serde(default)]
    pub width: f64,
}

fn white() -> String {
    "#ffffff".into()
}
fn black() -> String {
    "#000000".into()
}
fn auto() -> Value {
    json!("auto")
}
fn center() -> String {
    "center".into()
}
fn as_is() -> String {
    "como está".into()
}
fn no_stroke() -> Stroke {
    Stroke { color: white(), width: 0.0 }
}

/// A tag: its name (what the guion writes before `:`), the font role it letters as, and its style. `font`: a file
/// under the fonts folder, "" = TEXTO's; `size`: "auto" (like the raw's letters) or pt.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Tag {
    pub name: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub font: String,
    #[serde(default = "auto")]
    pub size: Value,
    #[serde(default = "black")]
    pub color: String,
    #[serde(default = "no_stroke")]
    pub stroke: Stroke,
    /// Its fill when it isn't `color`: `{kind, angle, stops}` (textstyle.rs in the app), and its shadow: `{color, opacity, angle,
    /// distance, blur, spread}`. As they come: the app and page.py read them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow: Option<Value>,
    /// A second outline `{width (past the first), color}`, an outer glow `{color, opacity, size}`, the text's opacity (0 to
    /// 100, none: whole) and letters one under another: the app's textstyle.rs Extra, page.py reads them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stroke2: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glow: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertical: Option<bool>,
    #[serde(default = "center")]
    pub align: String,
    /// "como está" | "MAYÚSCULAS"
    #[serde(default = "as_is")]
    pub case: String,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub bold: bool,
    /// Its font is its role's as `fuentes` said it or the house's: lettering takes another when the raw's letters are clearly
    /// another form (letterfit), where a font someone chose for the tag is always that. Not told (an older app, an agent): it
    /// stays while the font does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_font: Option<bool>,
    /// What it is for, in the team's words, for whoever reads the page; what to mind when using it; a file to take when its font
    /// lacks a letter. An older app doesn't send them: `tags_write` keeps them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
    /// Someone saved a look in it (Guardar en, Fuentes, an agent's `tag_from_text`): lettering and review take it over the raw's colour,
    /// outline and effects. Unset, those come from the raw and the tag says only its font. An older app doesn't send it: `tags_write` keeps it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<bool>,
    /// Its lines' leading as a share of the size, when someone set one by hand: else lettering's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leading: Option<f64>,
}

impl Tag {
    /// The entry's words as this tag sets them (its case).
    pub fn cased(&self, text: &str) -> String {
        if self.case == "MAYÚSCULAS" {
            text.to_uppercase()
        } else {
            text.to_string()
        }
    }
}

// ---- the parser (web/script.js's twin, the same cases: pipeline/psd/testdata/script_cases.json)

/// A tag's name to compare: capitals, no accents, single spaces.
pub fn norm_tag(s: &str) -> String {
    let plain: String = s.chars().map(unaccent).collect();
    plain.to_uppercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

fn unaccent(c: char) -> char {
    const FROM: &str = "áàäâãÁÀÄÂÃéèëêÉÈËÊíìïîÍÌÏÎóòöôõÓÒÖÔÕúùüûÚÙÜÛñÑçÇ";
    const TO: &str = "aaaaaAAAAAeeeeEEEEiiiiIIIIoooooOOOOOuuuuUUUUnNcC";
    FROM.chars().position(|x| x == c).and_then(|i| TO.chars().nth(i)).unwrap_or(c)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub tag: String,
    pub text: String,
    pub note: bool,
    pub page: Option<u64>,
    pub line: usize,
    pub unknown: bool,
}

fn page_mark(line: &str) -> Option<u64> {
    let l = line.to_lowercase();
    let rest = ["página", "pagina", "page", "pág.", "pag.", "pág", "pag", "pg.", "pg", "p"].iter().find_map(|p| l.strip_prefix(p))?;
    let rest = rest.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let tail = rest[digits.len()..].trim();
    if tail.is_empty() || (tail.chars().count() == 1 && ":.-".contains(tail)) {
        digits.parse().ok()
    } else {
        None
    }
}

/// A comment line (already trimmed): `#…`, `//…`. Never an entry, never lettered. -> its words.
fn comment(line: &str) -> Option<&str> {
    if line.starts_with('#') {
        return Some(line.trim_start_matches('#').trim_start());
    }
    line.strip_prefix("//").map(str::trim_start)
}

/// A line's words: `\#` and `\//` at its start are the literal characters (comics swear with `#@$%!`).
fn unescaped(line: &str) -> String {
    match line.strip_prefix('\\') {
        Some(rest) if rest.starts_with('#') || rest.starts_with("//") => rest.to_string(),
        _ => line.to_string(),
    }
}

/// `TAG: rest` of a line: the name (1–3 words of letters and digits, at least one letter: "12: 30" is a time) and the rest.
fn tag_of(line: &str) -> Option<(String, String)> {
    let (head, rest) = line.split_once(':')?;
    let name = head.split_whitespace().collect::<Vec<_>>().join(" ");
    let ok = name.chars().count() <= 40 && name.chars().any(char::is_alphabetic) && name.chars().all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == ' ') && name.split(' ').count() <= 3;
    ok.then(|| (name, rest.trim().to_string()))
}

/// A name no tag has yet reads as a new tag only in capitals and with no digit ("Capítulo 3: el regreso", "A LAS 12: nos
/// vemos" are lines of text).
fn new_tag(name: &str) -> bool {
    name == name.to_uppercase() && !name.chars().any(|c| c.is_ascii_digit())
}

/// The guion read into entries in order. `tags`: the work's tag names.
pub fn parse(text: &str, tags: &[String]) -> Vec<Parsed> {
    let known: std::collections::HashMap<String, &String> = tags.iter().map(|t| (norm_tag(t), t)).collect();
    let mut out = vec![];
    let mut page = None;
    let mut cur: Option<(Parsed, Vec<String>)> = None;
    let end = |cur: &mut Option<(Parsed, Vec<String>)>, out: &mut Vec<Parsed>| {
        if let Some((mut p, lines)) = cur.take() {
            if !lines.is_empty() {
                p.text = lines.join("\n");
                out.push(p);
            }
        }
    };
    for (i, raw) in text.replace("\r\n", "\n").replace('\r', "\n").split('\n').enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            end(&mut cur, &mut out);
            continue;
        }
        if let Some(n) = page_mark(line) {
            end(&mut cur, &mut out);
            page = Some(n);
            continue;
        }
        // (in the middle of an entry it is skipped: adding a comment never splits an entry nor moves a link)
        if let Some(note) = comment(line) {
            out.push(Parsed { tag: String::new(), text: note.to_string(), note: true, page, line: i, unknown: false });
            continue;
        }
        if let Some((_, lines)) = cur.as_mut() {
            lines.push(unescaped(line));
            continue;
        }
        let mut p = Parsed { tag: "TEXTO".into(), text: String::new(), note: false, page, line: i, unknown: false };
        let mut lines = vec![];
        match tag_of(line) {
            Some((name, rest)) if known.contains_key(&norm_tag(&name)) || new_tag(&name) => {
                match known.get(&norm_tag(&name)) {
                    Some(t) => p.tag = (*t).clone(),
                    None => {
                        p.tag = name;
                        p.unknown = true;
                    }
                }
                if !rest.is_empty() {
                    lines.push(unescaped(&rest));
                }
            }
            _ => lines.push(unescaped(line)),
        }
        cur = Some((p, lines));
    }
    end(&mut cur, &mut out);
    out
}

/// How many entries the guion's text has (notes aside): what `pins` counts.
pub fn entry_count(text: &str, tags: &[String]) -> usize {
    parse(text, tags).iter().filter(|p| !p.note).count()
}

// ---- tags

fn tags_path(work: &Path) -> PathBuf {
    work.join(".capikoma").join("tags.json")
}

fn default_tag(name: &str, role: &str, font: &str) -> Tag {
    Tag {
        name: name.to_string(),
        role: role.to_string(),
        font: font.to_string(),
        size: auto(),
        gradient: None,
        shadow: None,
        stroke2: None,
        glow: None,
        opacity: None,
        vertical: None,
        color: black(),
        stroke: no_stroke(),
        align: center(),
        case: as_is(),
        italic: false,
        bold: false,
        soft_font: Some(true),
        usage: None,
        notes: None,
        fallback: None,
        look: None,
        leading: None,
    }
}

/// The work's tags: saved, else the defaults.
pub fn tags(work: &Path) -> Vec<Tag> {
    fuentes_moved(work);
    if let Some(t) = saved_tags(work) {
        return with_system(t);
    }
    DEFAULT_TAGS.iter().map(|(name, role, font)| default_tag(name, role, font)).collect()
}

/// A work's saved tags with SISTEMA (system windows, page.py `system_windows`) when none of them letters as `system`: tags saved
/// before it was a default have it too (script.py `tags` the same).
fn with_system(mut list: Vec<Tag>) -> Vec<Tag> {
    if !list.iter().any(|t| t.role == "system") {
        let (_, role, font) = DEFAULT_TAGS[7];
        let t = new_for_role(role, font, &list);
        list.push(t);
    }
    list
}

fn saved_tags(work: &Path) -> Option<Vec<Tag>> {
    let v: Value = serde_json::from_slice(&std::fs::read(tags_path(work)).ok()?).ok()?;
    serde_json::from_value(v["tags"].clone()).ok()
}

/// The work's font per role: the first tag of that role with a font, else TEXTO's (page.py's `font_roles` reads the same).
pub fn role_fonts(list: &[Tag]) -> Vec<(&'static str, String)> {
    let of = |role: &str| list.iter().find(|t| t.role == role && !t.font.is_empty()).map(|t| t.font.clone());
    let texto = of("dialogue").unwrap_or_else(|| DEFAULT_TAGS[0].2.to_string());
    ROLES.iter().map(|r| (*r, of(r).unwrap_or_else(|| texto.clone()))).collect()
}

// ---- role fonts as an older app says them (api/project/fonts: Estable's Configuración, Fuentes)

/// Each role's font as `[{rol, fuente, uso}]`: what a work with no tags of its own gave (none), and each role's tag since.
pub fn old_role_rows(work: &Path) -> Vec<Value> {
    fuentes_moved(work);
    let Some(list) = saved_tags(work) else { return vec![] };
    ROLES
        .iter()
        .filter_map(|r| list.iter().find(|t| t.role == *r && !t.font.is_empty()))
        .map(|t| json!({"rol": t.role, "fuente": t.font, "uso": t.usage.clone().unwrap_or_default()}))
        .collect()
}

/// An older app's Guardar: what differs from what it was told (`old_role_rows`) goes to those roles' tags' fonts, with no
/// page touched (its screen says so). A role it took out goes back to TEXTO's. -> changed.
pub fn take_old_role_rows(work: &Path, rows: &[(String, String, String)]) -> anyhow::Result<bool> {
    let was = old_role_rows(work);
    let mut list = tags(work);
    let mut changed = false;
    for (role, font, usage) in rows {
        if !ROLES.contains(&role.as_str()) || was.iter().any(|w| w["rol"] == role.as_str() && w["fuente"] == font.as_str()) {
            continue;
        }
        let at = list.iter().position(|t| t.role == *role && !t.font.is_empty()).or_else(|| list.iter().position(|t| t.role == *role));
        match at {
            Some(i) => {
                list[i].font.clone_from(font);
                list[i].soft_font = Some(true);
            }
            None => list.push(new_for_role(role, font, &list)),
        }
        if let (Some(i), false) = (list.iter().position(|t| t.role == *role), usage.is_empty()) {
            list[i].usage = Some(usage.clone());
        }
        changed = true;
    }
    for w in &was {
        let role = w["rol"].as_str().unwrap_or_default();
        if role != "dialogue" && !rows.iter().any(|(r, _, _)| r == role) {
            if let Some(t) = list.iter_mut().find(|t| t.role == role && !t.font.is_empty()) {
                t.font.clear();
                changed = true;
            }
        }
    }
    if changed {
        save_tags(work, &list)?;
    }
    Ok(changed)
}

/// A tag for a role that has none: the default's name unless the work has another tag by it.
fn new_for_role(role: &str, font: &str, list: &[Tag]) -> Tag {
    let base = DEFAULT_TAGS.iter().find(|(_, r, _)| *r == role).map_or(role, |(n, _, _)| n);
    let name = free_name(base, list);
    default_tag(&name, role, font)
}

fn free_name(base: &str, list: &[Tag]) -> String {
    let taken = |n: &str| list.iter().any(|t| norm_tag(&t.name) == norm_tag(n));
    if !taken(base) {
        return base.to_string();
    }
    (2..).map(|i| format!("{base} {i}")).find(|n| !taken(n)).unwrap_or_else(|| base.to_string())
}

// ---- one-time: remove after 2026-11-14. rules.yaml's `fuentes` go into the tags, once for each work.

/// A `fuentes` entry as rules.yaml had it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Fuente {
    pub rol: String,
    pub fuente: String,
    pub uso: String,
    pub notas: String,
    pub alternativa: String,
}

/// The entries of a rules.yaml's text, and that the block is there at all.
pub fn read_fuentes(rules: &str) -> (Vec<Fuente>, bool) {
    let v: serde_yaml::Value = serde_yaml::from_str(rules).unwrap_or(serde_yaml::Value::Null);
    let Some(block) = v.get("fuentes") else { return (vec![], false) };
    let s = |e: &serde_yaml::Value, k: &str| e.get(k).and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
    let list = block.as_sequence().into_iter().flatten().map(|e| Fuente { rol: s(e, "rol"), fuente: s(e, "fuente"), uso: s(e, "uso"), notas: s(e, "notas"), alternativa: s(e, "alternativa") }).filter(|f| !f.fuente.is_empty()).collect();
    (list, true)
}

/// A tag's name out of a font file's: "Fuentes CON TILDE/Bernard MT Condensed.ttf" is BERNARD MT CONDENSED.
fn name_of_font(file: &str, list: &[Tag]) -> String {
    let leaf = file.rsplit('/').next().unwrap_or(file);
    let stem = leaf.rsplit_once('.').map_or(leaf, |(n, _)| n);
    let words: Vec<String> = stem.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(3).map(str::to_uppercase).collect();
    free_name(&if words.is_empty() { "FUENTE".to_string() } else { words.join(" ") }, list).split_whitespace().take(3).collect::<Vec<_>>().join(" ")
}

/// The tags a work's `fuentes` make, from its tags (or the defaults with no font yet). `take`: a role's entry replaces the
/// role's font, as a font just written does; else a tag's font stays and the entry's joins as a tag of its own.
/// Every tag ends with the font it letters with today (its role's, or the house's), so no page reads differently.
pub fn fuentes_into_tags(saved: Option<Vec<Tag>>, entries: &[Fuente], take: bool) -> Vec<Tag> {
    let mut list = saved.unwrap_or_else(|| DEFAULT_TAGS.iter().map(|(n, r, _)| default_tag(n, r, "")).collect());
    let some = |s: &str| (!s.is_empty()).then(|| s.to_string());
    let mut own: Vec<&Fuente> = vec![];
    for f in entries {
        if !ROLES.contains(&f.rol.as_str()) {
            own.push(f);
            continue;
        }
        let at = list.iter().position(|t| t.role == f.rol);
        // (a work's own tag named like the default of a role that has no tag: it is that role's)
        let at = at.or_else(|| {
            let (n, _, _) = DEFAULT_TAGS.iter().find(|(_, r, _)| *r == f.rol)?;
            let i = list.iter().position(|t| norm_tag(&t.name) == norm_tag(n))?;
            list[i].role.clone_from(&f.rol);
            Some(i)
        });
        let Some(i) = at else {
            let mut t = new_for_role(&f.rol, &f.fuente, &list);
            (t.usage, t.notes, t.fallback) = (some(&f.uso), some(&f.notas), some(&f.alternativa));
            list.push(t);
            continue;
        };
        if list[i].font.is_empty() || take {
            list[i].font.clone_from(&f.fuente);
            list[i].soft_font = Some(true);
        } else if list[i].font != f.fuente {
            own.push(f);
            continue;
        }
        let t = &mut list[i];
        t.usage = t.usage.take().or_else(|| some(&f.uso));
        t.notes = t.notes.take().or_else(|| some(&f.notas));
        t.fallback = t.fallback.take().or_else(|| some(&f.alternativa));
    }
    for f in own {
        // (a font a tag already has: its use goes in that tag's notes)
        if let Some(t) = list.iter_mut().find(|t| t.font == f.fuente) {
            if !f.uso.is_empty() {
                t.notes = Some(t.notes.take().map_or(format!("También: {}", f.uso), |n| format!("{n}. También: {}", f.uso)));
            }
            continue;
        }
        let name = name_of_font(&f.fuente, &list);
        let mut t = default_tag(&name, "dialogue", &f.fuente);
        (t.usage, t.notes, t.fallback) = (some(&f.uso), some(&f.notas), some(&f.alternativa));
        // (it isn't its role's: an entry that names this tag wants this font)
        t.soft_font = None;
        list.push(t);
    }
    for (name, role, house) in DEFAULT_TAGS {
        if list.iter().any(|t| t.role == role) {
            continue;
        }
        // (a work's TITULO that lettered as dialogue was the title's own: `title` had no tag to give it its font)
        if let Some(t) = list.iter_mut().find(|t| norm_tag(&t.name) == norm_tag(name) && !t.font.is_empty()) {
            t.role = role.to_string();
            continue;
        }
        let t = new_for_role(role, house, &list);
        list.push(t);
    }
    // (an empty font was the house's for its role; since this move, empty is TEXTO's: what each lettered with stays written)
    let house = |role: &str| DEFAULT_TAGS.iter().find(|(_, r, _)| *r == role).map_or(DEFAULT_TAGS[0].2, |(_, _, f)| f);
    let firsts: Vec<(String, String)> = ROLES.iter().map(|r| (r.to_string(), list.iter().find(|t| t.role == *r && !t.font.is_empty()).map_or_else(|| house(r).to_string(), |t| t.font.clone()))).collect();
    for t in &mut list {
        if t.font.is_empty() {
            t.soft_font = Some(true);
            t.font = firsts.iter().find(|(r, _)| *r == t.role).map_or_else(|| house(&t.role).to_string(), |(_, f)| f.clone());
        }
    }
    list
}

/// The rules' text without its `fuentes` block; the rest of the file and its comments stay.
pub fn without_fuentes(text: &str) -> String {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if let Some(at) = lines.iter().position(|l| l.starts_with("fuentes:")) {
        let mut end = at + 1;
        while end < lines.len() && (lines[end].starts_with([' ', '\t', '-']) || lines[end].trim().is_empty()) {
            end += 1;
        }
        // (the blank line before what follows stays)
        while end > at + 1 && lines[end - 1].trim().is_empty() {
            end -= 1;
        }
        lines.drain(at..end);
    }
    lines.join("\n")
}

const FUENTES_KEPT: &str = "fuentes-moved.yaml";
const FUENTES_SEEN: &str = "fuentes-moved";

/// A work whose rules.yaml still has `fuentes`: they go to its tags, and the block to `.capikoma/fuentes-moved.yaml`
/// (the way back). -> moved.
pub fn fuentes_moved(work: &Path) -> bool {
    let path = work.join("rules.yaml");
    let Ok(text) = std::fs::read_to_string(&path) else { return false };
    if !text.lines().any(|l| l.starts_with("fuentes:")) {
        return false;
    }
    match move_fuentes(work, &path, &text) {
        Ok(()) => {
            tracing::info!("one-time: fuentes of {} are its tags now", work.display());
            true
        }
        Err(e) => {
            tracing::warn!("one-time: fuentes of {} stay: {e}", work.display());
            false
        }
    }
}

fn move_fuentes(work: &Path, path: &Path, text: &str) -> anyhow::Result<()> {
    let (entries, _) = read_fuentes(text);
    serde_yaml::from_str::<serde_yaml::Value>(text)?;
    let rest = without_fuentes(text);
    serde_yaml::from_str::<serde_yaml::Value>(&rest)?;
    let dir = work.join(".capikoma");
    std::fs::create_dir_all(&dir)?;
    let kept = dir.join(FUENTES_KEPT);
    if !kept.exists() {
        write_atomic(&kept, text.as_bytes())?;
    }
    let saved = saved_tags(work);
    if saved.is_some() || !entries.is_empty() {
        save_tags(work, &fuentes_into_tags(saved, &entries, false))?;
    }
    write_atomic(path, rest.as_bytes())
}

/// A rules.yaml someone writes with `fuentes` (an older app, an agent): those fonts go to the tags, the rest is what's written.
/// -> the text to keep, and that the tags changed.
pub fn rules_written(work: &Path, text: &str) -> anyhow::Result<(String, bool)> {
    let (entries, there) = read_fuentes(text);
    if !there {
        return Ok((text.to_string(), false));
    }
    let now = tags(work);
    let list = fuentes_into_tags(Some(now.clone()), &entries, true);
    let changed = list != now;
    if changed {
        save_tags(work, &list)?;
    }
    Ok((without_fuentes(text), changed))
}

/// Every work of the library, at the server's start. The works with tags and no block get their empty fonts written too, once
/// in the library's life (`.capikoma/fuentes-moved`).
pub fn move_all_fuentes(root: &Path) {
    let seen = root.join(".capikoma").join(FUENTES_SEEN);
    let first = !seen.exists();
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let work = e.path();
        if !work.join("rules.yaml").is_file() {
            continue;
        }
        if !fuentes_moved(&work) && first {
            if let Some(saved) = saved_tags(&work).filter(|t| t.iter().any(|x| x.font.is_empty()) || !ROLES.iter().all(|r| t.iter().any(|x| x.role == *r))) {
                if let Err(e) = save_tags(&work, &fuentes_into_tags(Some(saved), &[], false)) {
                    tracing::warn!("one-time: tags of {}: {e}", work.display());
                }
            }
        }
    }
    if first {
        if let Err(e) = write_atomic(&seen, b"1") {
            tracing::warn!("one-time: {}: {e}", seen.display());
        }
    }
}

/// What the move would make of every work of `root`, written nowhere: `capikoma --fuentes-dry-run <root>`.
pub fn dry_run_fuentes(root: &Path) -> String {
    let mut out = String::new();
    let mut works: Vec<PathBuf> = std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("rules.yaml").is_file()).collect();
    works.sort();
    for work in works {
        let text = std::fs::read_to_string(work.join("rules.yaml")).unwrap_or_default();
        let (entries, there) = read_fuentes(&text);
        let saved = saved_tags(&work);
        out.push_str(&format!("{}: {} fuentes, {}\n", work.file_name().unwrap_or_default().to_string_lossy(), entries.len(), if saved.is_some() { "with tags" } else { "no tags file" }));
        if saved.is_none() && entries.is_empty() {
            out.push_str(&format!("  nothing written{}: the default tags\n", if there { " but the empty block" } else { "" }));
            continue;
        }
        for t in fuentes_into_tags(saved, &entries, false) {
            out.push_str(&format!("  {} ({}): {}{}\n", t.name, t.role, t.font, t.fallback.as_deref().map_or(String::new(), |f| format!(" | sin letras: {f}"))));
        }
    }
    out
}

// ---- end of one-time

// ---- one-time: remove after 2026-12-01. A guion's `N| ` pins leave its text for its entries' `item`, once in the library's
// life (`.capikoma/pins-moved`). The record keeps its shape: 3.57.0 reads the file as before (its `text`, its `entries`).

const PINS_SEEN: &str = "pins-moved";

/// `N| rest` of an entry's first line as 3.57.0 read it: the item and the rest.
fn old_pin(line: &str) -> Option<(u64, String)> {
    let (head, rest) = line.split_once('|')?;
    let head = head.trim();
    if head.is_empty() || head.len() > 4 || !head.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((head.parse().ok()?, rest.trim().to_string()))
}

/// A guion's text and its entries (a stored guion, its `cut`, its `undo`'s `snap`) with the `N| ` of each entry's first line
/// moved to that entry's `item`, nothing else changed. -> how many moved.
/// A guion's text with its entries pinned in it (`3| TEXTO: …`, as GET script and the chapter's translator show it): the
/// text without them and each entry's pin, in order (a note none). None when no entry has one. The Fire Punch testers'
/// agents wrote «1| TEXTO:» and it was lettered as words, every entry one item off.
pub fn pins_in_text(text: &str) -> Option<(String, Vec<Option<u64>>)> {
    let mut v = json!({"text": text});
    let parsed: Vec<Parsed> = parse(text, &[]).into_iter().filter(|p| !p.note).collect();
    let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
    let mut pins = vec![None; parsed.len()];
    for (k, p) in parsed.iter().enumerate() {
        let Some(line) = lines.get(p.line) else { continue };
        let (body, cr) = line.strip_suffix('\r').map_or((line.as_str(), ""), |b| (b, "\r"));
        if let Some((n, rest)) = old_pin(body.trim()) {
            pins[k] = Some(n);
            lines[p.line] = format!("{rest}{cr}");
        }
    }
    if pins.iter().all(Option::is_none) {
        return None;
    }
    v["text"] = json!(lines.join("\n"));
    Some((v["text"].as_str().unwrap_or_default().to_string(), pins))
}

fn unpin_one(v: &mut Value) -> usize {
    let Some(text) = v["text"].as_str().map(str::to_string) else { return 0 };
    let parsed: Vec<Parsed> = parse(&text, &[]).into_iter().filter(|p| !p.note).collect();
    let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
    let mut pins = vec![None; parsed.len()];
    for (k, p) in parsed.iter().enumerate() {
        let Some(line) = lines.get(p.line) else { continue };
        // (a line ending in `\r` keeps it)
        let (body, cr) = line.strip_suffix('\r').map_or((line.as_str(), ""), |b| (b, "\r"));
        if let Some((n, rest)) = old_pin(body.trim()) {
            pins[k] = Some(n);
            lines[p.line] = format!("{rest}{cr}");
        }
    }
    let moved = pins.iter().flatten().count();
    if moved == 0 {
        return 0;
    }
    v["text"] = json!(lines.join("\n"));
    // (the entries are the text's in order; a record where they aren't keeps its own)
    if let Some(entries) = v["entries"].as_array_mut().filter(|e| e.len() == pins.len()) {
        for (e, pin) in entries.iter_mut().zip(&pins) {
            if let (Some(n), Some(m)) = (pin, e.as_object_mut()) {
                m.insert("item".into(), json!(n));
            }
        }
    }
    moved
}

/// One stored guion file. -> how many pins moved (0: left as it was).
pub fn unpin_file(path: &Path) -> anyhow::Result<usize> {
    let mut v: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut moved = unpin_one(&mut v);
    if v["cut"].is_object() {
        moved += unpin_one(&mut v["cut"]);
    }
    if v["undo"]["snap"].is_object() {
        moved += unpin_one(&mut v["undo"]["snap"]);
    }
    if moved > 0 {
        write_atomic(path, &serde_json::to_vec_pretty(&v)?)?;
    }
    Ok(moved)
}

fn guion_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            guion_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "json") {
            out.push(p);
        }
    }
}

/// A moved file as the move left it: the file, its version, each pinned entry's id, words and item.
pub type MovedFile = (PathBuf, u64, Vec<(String, String, u64)>);

/// What the move did: counts, and each changed file's pins as it left them (`kept_after_deploy`).
#[derive(Debug, Default)]
pub struct PinsMoved {
    pub read: usize,
    pub changed: usize,
    pub pins: usize,
    pub bad: usize,
    pub files: Vec<MovedFile>,
}

/// Every work's stored guiones (`<work>/.capikoma/script/**.json`).
pub fn move_pins_in(root: &Path) -> PinsMoved {
    let mut out = PinsMoved::default();
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let mut files = vec![];
        guion_files(&e.path().join(".capikoma").join("script"), &mut files);
        for f in files {
            out.read += 1;
            match unpin_file(&f) {
                Ok(0) => {}
                Ok(n) => {
                    out.changed += 1;
                    out.pins += n;
                    let s: Stored = serde_json::from_slice(&std::fs::read(&f).unwrap_or_default()).unwrap_or_default();
                    let pins = s.entries.iter().filter_map(|e| Some((e.id.clone(), e.text.clone(), e.item?))).collect();
                    out.files.push((f, s.version, pins));
                }
                Err(_) => out.bad += 1,
            }
        }
    }
    out
}

/// At the server's start, once: the pins out of every guion's text. Only counts are logged. -> what `kept_after_deploy` checks.
pub fn move_all_pins(root: &Path) -> PinsMoved {
    let seen = root.join(".capikoma").join(PINS_SEEN);
    if seen.exists() {
        return PinsMoved::default();
    }
    let m = move_pins_in(root);
    tracing::info!("one-time: guion pins: {} files read, {} changed, {} pins moved, {} unreadable", m.read, m.changed, m.pins, m.bad);
    if let Err(e) = write_atomic(&seen, b"1") {
        tracing::warn!("one-time: {}: {e}", seen.display());
    }
    m
}

/// The deploy's seconds: the old server (3.57.0, still answering beside this one) reads the moved files fine, but its
/// `heal` on a page opened then rewrites the guion from its text, where the pins no longer are: the same version, the
/// entries without their items. Once it is gone, each such entry (its id and words as the move left them, the version
/// unchanged: nobody wrote since) gets its pin back. -> how many.
pub fn kept_after_deploy(moved: &PinsMoved) -> usize {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut back = 0;
    for (f, version, pins) in &moved.files {
        let Ok(mut v) = std::fs::read(f).map_err(anyhow::Error::from).and_then(|b| Ok(serde_json::from_slice::<Value>(&b)?)) else { continue };
        if v["version"].as_u64() != Some(*version) {
            continue;
        }
        let mut n = 0;
        for e in v["entries"].as_array_mut().into_iter().flatten() {
            if !e["item"].is_null() {
                continue;
            }
            if let Some((_, _, item)) = pins.iter().find(|(id, text, _)| e["id"].as_str() == Some(id.as_str()) && e["text"].as_str() == Some(text.as_str())) {
                e["item"] = json!(item);
                n += 1;
            }
        }
        if n > 0 && serde_json::to_vec_pretty(&v).map_err(anyhow::Error::from).and_then(|b| write_atomic(f, &b)).is_ok() {
            back += n;
        }
    }
    back
}

// ---- end of one-time

/// The tags checked: a name each (1–3 words of letters and digits, no two alike without case or accents), a known role.
pub fn check_tags(list: &[Tag]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for t in list {
        let ok = tag_of(&format!("{}:", t.name)).is_some();
        if !ok {
            return Err(format!("la etiqueta {:?} debe ser de 1 a 3 palabras, con letras y números", t.name));
        }
        if !seen.insert(norm_tag(&t.name)) {
            return Err(format!("la etiqueta {} está dos veces", t.name));
        }
        if !ROLES.contains(&t.role.as_str()) {
            return Err(format!("el rol {:?} de {} no existe (roles: {})", t.role, t.name, ROLES.join(", ")));
        }
        if !(t.size == auto() || t.size.as_f64().is_some_and(|s| s > 0.0 && s <= 1296.0)) {
            return Err(format!("el tamaño de {} es \"auto\" o un número de pt", t.name));
        }
        // (a family's name or a file under the fonts folder, never out of it)
        let inside = |f: &str| !f.starts_with(['/', '\\']) && !f.contains('\\') && !f.contains(':') && !f.split('/').any(|p| p == "..");
        if !inside(&t.font) || !t.fallback.as_deref().is_none_or(inside) {
            return Err(format!("la fuente de {} debe ser de la biblioteca", t.name));
        }
        if !["como está", "MAYÚSCULAS"].contains(&t.case.as_str()) {
            return Err(format!("el caso de {} es \"como está\" o \"MAYÚSCULAS\"", t.name));
        }
    }
    Ok(())
}

/// What a saved list doesn't say and its tags had (by name, or by `rename` its old name): the parts an older app doesn't know;
/// and TEXTO's font, never empty: every other tag falls back on it.
pub fn kept_on_save(list: &mut [Tag], was: &[Tag], rename: Option<(&str, &str)>) {
    for t in list.iter_mut() {
        let old_name = rename.filter(|(_, to)| norm_tag(to) == norm_tag(&t.name)).map_or(t.name.as_str(), |(from, _)| from).to_string();
        let Some(o) = was.iter().find(|x| norm_tag(&x.name) == norm_tag(&old_name)) else { continue };
        t.usage = t.usage.take().or_else(|| o.usage.clone());
        t.notes = t.notes.take().or_else(|| o.notes.clone());
        t.fallback = t.fallback.take().or_else(|| o.fallback.clone());
        t.look = t.look.take().or(o.look);
        t.leading = t.leading.take().or(o.leading);
        if t.soft_font.is_none() && t.font == o.font {
            t.soft_font = o.soft_font;
        }
        if t.font.is_empty() && norm_tag(&t.name) == norm_tag(DEFAULT_TAGS[0].0) {
            t.font.clone_from(&o.font);
        }
    }
}

pub fn save_tags(work: &Path, list: &[Tag]) -> anyhow::Result<()> {
    let p = tags_path(work);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    write_atomic(&p, &serde_json::to_vec_pretty(&json!({"tags": list}))?)
}

/// The pages of the work with a guion, each with its languages: (chapter, page, languages).
pub fn pages_with_guion(work: &Path) -> Vec<(String, String, Vec<String>)> {
    let dir = work.join(".capikoma").join("script");
    let mut out: std::collections::BTreeMap<(String, String), Vec<String>> = Default::default();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let Some(chapter) = p.parent().and_then(|c| c.strip_prefix(&dir).ok()).map(|c| c.to_string_lossy().replace('\\', "/")) else { continue };
            let Some(mut parts) = p.file_name().and_then(|f| f.to_str()).map(|f| f.split('.').map(str::to_string).collect::<Vec<_>>()) else { continue };
            if parts.len() == 3 && parts[2] == "json" {
                let lang = parts.remove(1);
                out.entry((chapter, parts.remove(0))).or_default().push(lang);
            }
        }
    }
    out.into_iter().map(|((c, p), mut l)| {
        l.sort();
        (c, p, l)
    }).collect()
}

/// The entry-less default: a line or a text with no tag is this one.
pub const DEFAULT_TAG: &str = "TEXTO";

/// The texts of a page's language with tag `name`: those its entries say (placed, or lettered by a tool on their item), and
/// for the default tag those no entry says.
pub fn layers_with_tag(s: &Stored, items: &[Item], texts: &Texts, lang: &str, name: &str) -> Vec<String> {
    let k = norm_tag(name);
    let linked = links(s, items, texts, lang);
    let mut out: Vec<String> = s.entries.iter().zip(&linked).filter(|(e, _)| norm_tag(&e.tag) == k).filter_map(|(_, (_, l))| l.clone()).collect();
    // (a text whose entry left the guion stays on the page, and stays that tag's)
    out.extend(s.gone.iter().filter(|g| norm_tag(&g.tag) == k).map(|g| g.layer.clone()));
    if k == norm_tag(DEFAULT_TAG) {
        let said: std::collections::HashSet<&str> = linked.iter().filter_map(|(_, l)| l.as_deref()).chain(s.gone.iter().map(|g| g.layer.as_str())).collect();
        let mut free: Vec<String> = texts.by_name.keys().map(|n| format!("lang_{lang}/{n}")).filter(|l| !said.contains(l.as_str())).collect();
        free.sort();
        out.extend(free);
    }
    out
}

/// The texts of a page with tag `name`, all its languages.
pub fn page_layers_with_tag(page: &Page, langs: &[String], name: &str, live: &crate::liveops::LiveOps) -> Vec<String> {
    let its = items(page);
    langs.iter().flat_map(|l| layers_with_tag(&load(page, l), &its, &texts_now(page, l, live), l, name)).collect()
}

/// How many of a page's texts say each of `names`, in `langs`.
pub fn page_counts(page: &Page, langs: &[String], names: &[String], live: &crate::liveops::LiveOps) -> Vec<usize> {
    let its = items(page);
    let mut out = vec![0; names.len()];
    for l in langs {
        let (stored, texts) = (load(page, l), texts_now(page, l, live));
        for (i, n) in names.iter().enumerate() {
            out[i] += layers_with_tag(&stored, &its, &texts, l, n).len();
        }
    }
    out
}

/// A tag renamed in every guion of the work: the entries' `FROM:` first lines say `TO:` now (the same words after).
pub fn rename_everywhere(work: &Path, from: &str, to: &str) -> usize {
    let mut n = 0;
    let dir = work.join(".capikoma").join("script");
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let Some(mut s) = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Stored>(&b).ok()) else { continue };
            let text = rename_in(&s.text, from, to);
            let is_from = |t: &str| norm_tag(t) == norm_tag(from);
            if text != s.text || s.gone.iter().any(|g| is_from(&g.tag)) {
                s.text = text;
                for en in &mut s.entries {
                    if is_from(&en.tag) {
                        en.tag = to.to_string();
                    }
                }
                for g in &mut s.gone {
                    if is_from(&g.tag) {
                        g.tag = to.to_string();
                    }
                }
                // (what a Deshacer or a paste would go back to says the new name too)
                s.undo = None;
                if let Some(c) = &mut s.cut {
                    c.text = rename_in(&c.text, from, to);
                    for en in &mut c.entries {
                        if is_from(&en.tag) {
                            en.tag = to.to_string();
                        }
                    }
                }
                if serde_json::to_vec_pretty(&s).ok().is_some_and(|b| write_atomic(&p, &b).is_ok()) {
                    n += 1;
                }
            }
        }
    }
    n
}

fn rename_in(text: &str, from: &str, to: &str) -> String {
    let mut out = vec![];
    let mut first = true;
    for line in text.split('\n') {
        let t = line.trim();
        let mut l = line.to_string();
        if first && !t.is_empty() && comment(t).is_none() {
            if let Some((name, rest)) = tag_of(t) {
                if norm_tag(&name) == norm_tag(from) {
                    l = if rest.is_empty() { format!("{to}:") } else { format!("{to}: {rest}") };
                }
            }
        }
        // (a comment leaves things as they were: it may sit between an entry's lines)
        first = t.is_empty() || page_mark(t).is_some() || (first && comment(t).is_some());
        out.push(l);
    }
    out.join("\n")
}

/// The guion's text with its `k`-th entry (notes aside) saying tag `to`, its words as they were.
pub fn retag_line(text: &str, k: usize, to: &str, tag_names: &[String]) -> Option<String> {
    let at = parse(text, tag_names).into_iter().filter(|p| !p.note).nth(k)?;
    let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
    let line = lines.get(at.line)?.trim().to_string();
    let words = match tag_of(&line) {
        Some((name, words)) if tag_names.iter().any(|t| norm_tag(t) == norm_tag(&name)) || new_tag(&name) => words,
        _ => line,
    };
    lines[at.line] = if words.is_empty() { format!("{to}:") } else { format!("{to}: {words}") };
    Some(lines.join("\n"))
}

/// The guion's text with the entry of text `layer` saying tag `to`; None when it says it already or it has no entry.
pub fn retagged(page: &Page, lang: &str, layer: &str, to: &str, tag_names: &[String], live: &crate::liveops::LiveOps) -> Option<String> {
    let s = load(page, lang);
    let now = links(&s, &items(page), &texts_now(page, lang, live), lang);
    let k = now.iter().position(|(_, l)| l.as_deref() == Some(layer))?;
    (norm_tag(&s.entries.get(k)?.tag) != norm_tag(to)).then(|| retag_line(&s.text, k, to, tag_names)).flatten()
}

// ---- a page's guion

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Entry {
    pub id: String,
    pub tag: String,
    pub text: String,
    /// The item it was placed in (else the k-th item to letter).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    /// The item it is pinned to: it never shifts onto another. Kept beside its words, never in the guion's text: the app
    /// shows it in the editor's gutter, an agent says it in `pins`, Enlazar sets it to its text's item.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<u64>,
    /// Someone changed the placed layer's words: it no longer follows the entry.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edited: bool,
    /// A person changed that layer's style by hand (a `style` op with `hand`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub styled: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Stored {
    pub text: String,
    pub version: u64,
    #[serde(default)]
    pub by: String,
    #[serde(default)]
    pub at: u64,
    #[serde(default)]
    pub next: u64,
    pub entries: Vec<Entry>,
    /// The page's texts no entry holds, in the guion's order with the entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gone: Vec<Gone>,
    /// The guion as it was when everything was cut: what a guess made on the paste after it goes back to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<Box<Snap>>,
    /// What Deshacer puts back after a write that changed texts by a guess.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<Box<Undo>>,
}

/// A text on the page no entry holds: an entry's, taken out of the guion (its words and tag as they were), or one no
/// entry ever had (`tag` empty, `text` its words on the page).
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Gone {
    pub layer: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tag: String,
    #[serde(default)]
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edited: bool,
    /// Its place among the entries and the other gone ones.
    #[serde(default)]
    pub at: usize,
    /// A person left it without an entry (Enlazar): only a person links it again, whatever its words.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub apart: bool,
}

/// A guion's text and links at one moment.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Snap {
    pub text: String,
    pub entries: Vec<Entry>,
    #[serde(default)]
    pub gone: Vec<Gone>,
}

/// A write's way back: only from the version it made (`version`), the guion in `snap` and the words each text had.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Undo {
    pub version: u64,
    pub snap: Snap,
    pub back: Vec<(String, String)>,
    /// The sizes and places a fit changed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<Value>,
}

pub fn path(page: &Page, lang: &str) -> PathBuf {
    page.dir.join(".capikoma").join("script").join(&page.chapter).join(format!("{}.{lang}.json", page.page))
}

/// Someone wrote this page's guion, with no entries when it has nothing to letter.
pub fn written(page: &Page, lang: &str) -> bool {
    path(page, lang).exists()
}

pub fn load(page: &Page, lang: &str) -> Stored {
    std::fs::read(path(page, lang)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn store(page: &Page, lang: &str, s: &Stored) -> anyhow::Result<()> {
    let p = path(page, lang);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    write_atomic(&p, &serde_json::to_vec_pretty(s)?)
}

/// A text (or an old entry with no text yet) a new entry could be.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cand {
    /// The entry it was (none: a text no entry ever had).
    pub id: String,
    /// Empty: a text no entry ever had, any tag fits it.
    pub tag: String,
    /// The entry's words, or the text's own.
    pub words: String,
    pub layer: Option<String>,
    pub n: Option<u64>,
    pub item: Option<u64>,
    pub edited: bool,
    pub styled: bool,
    /// It was in the guion at the last write.
    pub live: bool,
    /// Left without an entry by hand: no new entry takes it.
    pub apart: bool,
}

/// Which step of `reconcile` paired an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The same tag and words.
    Same,
    /// The same words, another tag.
    Retag,
    /// Similar words, in a gap whose counts differ.
    Similar,
    /// In order, in a gap with as many of each.
    Order,
}

/// Words as they are compared: no case, however the lines break (and a word a line break hyphenated, as page_auto's
/// `PARTI-\nCIPAR`, whole).
fn match_key(s: &str) -> String {
    norm_text(&s.replace("-\n", ""))
}

/// The letters of words with no space or line break at all: a break the text's box made (or a fit, or an agent copying a
/// text's lines) never makes them other words. «S\nUPERMAN» is «SUPERMAN»; only the guion's own breaks, typed by a person
/// in it, count as its words.
fn same_letters(a: &str, b: &str) -> bool {
    let k = |s: &str| s.replace("-\n", "").chars().filter(|c| !c.is_whitespace()).flat_map(char::to_lowercase).collect::<String>();
    k(a) == k(b)
}

/// How alike two texts must be, 0 to 1, to be the same balloon where the counts differ. Measured on 457 real entries of
/// 55 pages (.bench/nat40/threshold.py): two different sentences of a page reach 0.52 at most (past that, only near
/// copies, 0.8 and up); at 0.55 an entry passes with one word changed 76% of the time, one added 80%, two changed in a
/// longer one 83% (the rest: short entries, where one word is most of them; order pairs those when the counts are equal).
const SIMILAR: f64 = 0.55;
/// Fewer letters than this say too little to be alike: "NO" and "SI", "HOLA" and "HOY" (only order pairs them).
const SIMILAR_MIN: usize = 5;
/// A gap past this many pairs (entries × texts) isn't compared by words: a save stays imperceptible.
const SIMILAR_MOST: usize = 40_000;
/// Letters of a text compared.
const SIMILAR_CHARS: usize = 300;

/// The letters and digits that count for `similarity`: no case, no accents, no punctuation.
fn loose(s: &str) -> Vec<char> {
    let mut out = vec![];
    for c in s.chars() {
        let c = unaccent(c);
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if out.last().is_some_and(|l| *l != ' ') {
            out.push(' ');
        }
    }
    while out.last() == Some(&' ') {
        out.pop();
    }
    out.truncate(SIMILAR_CHARS);
    out
}

/// The edit distance of two texts, or None past `most` (it stops as soon as no way can be under it).
fn distance(a: &[char], b: &[char], most: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > most {
        return None;
    }
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        let mut low = row[0];
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diag + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            diag = up;
            low = low.min(row[j + 1]);
        }
        if low > most {
            return None;
        }
    }
    Some(row[b.len()]).filter(|d| *d <= most)
}

/// `similarity` on texts already `loose`; 0 under `least`.
fn similar_loose(a: &[char], b: &[char], least: f64) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a == b {
        return 1.0;
    }
    let letters = |w: &[char]| w.iter().filter(|c| **c != ' ').count();
    if letters(a).min(letters(b)) < SIMILAR_MIN {
        return 0.0;
    }
    let long = a.len().max(b.len());
    let most = ((1.0 - least) * long as f64).ceil() as usize;
    distance(a, b, most).map_or(0.0, |d| 1.0 - d as f64 / long as f64)
}

/// How alike two texts are: 1 the same letters, 0 nothing in common (edit distance over the longer one); 0 under
/// SIMILAR_MIN letters unless they are the same letters.
pub fn similarity(a: &str, b: &str) -> f64 {
    similar_loose(&loose(a), &loose(b), 0.0)
}

/// New entries against every text that could be theirs (`cands`, in the guion's order), each step only on what is still
/// free: (1) the same tag and words, their longest common run, then the rest out of order (a block moved); (2) the same
/// words under another tag; then, between the pairs kept in order, (3) similar words where the counts differ and (4) in
/// order where they are the same. The rest pair with nothing: a new entry stays unplaced, a text without an entry.
pub fn reconcile(cands: &[Cand], new: &[Parsed]) -> Vec<Option<(usize, Step)>> {
    let (n, m) = (cands.len(), new.len());
    let ck: Vec<String> = cands.iter().map(|c| match_key(&c.words)).collect();
    let nk: Vec<String> = new.iter().map(|p| match_key(&p.text)).collect();
    let tag_fits = |i: usize, j: usize| cands[i].tag.is_empty() || norm_tag(&cands[i].tag) == norm_tag(&new[j].tag);
    let holds = |i: usize| cands[i].layer.is_some();
    let same = |i: usize, j: usize| holds(i) && !cands[i].apart && ck[i] == nk[j] && tag_fits(i, j);
    let mut pairs: Vec<Option<(usize, Step)>> = vec![None; m];
    let mut used: Vec<bool> = cands.iter().map(|c| c.apart).collect();
    // ---- 1: the longest common run, on the texts
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if same(i, j) { dp[i + 1][j + 1] + 1 } else { dp[i + 1][j].max(dp[i][j + 1]) };
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if same(i, j) && dp[i][j] == dp[i + 1][j + 1] + 1 {
            pairs[j] = Some((i, Step::Same));
            used[i] = true;
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut first_free = |pairs: &mut Vec<Option<(usize, Step)>>, step: Step, fits: &dyn Fn(usize, usize) -> bool| {
        for j in 0..m {
            if pairs[j].is_none() {
                if let Some(i) = (0..n).find(|&i| !used[i] && fits(i, j)) {
                    pairs[j] = Some((i, step));
                    used[i] = true;
                }
            }
        }
    };
    // (the rest of the exact ones, out of order; an entry with no text yet is its old self, by its words)
    first_free(&mut pairs, Step::Same, &same);
    first_free(&mut pairs, Step::Same, &|i, j| !holds(i) && ck[i] == nk[j] && tag_fits(i, j));
    // ---- 2: the same words, another tag
    first_free(&mut pairs, Step::Retag, &|i, j| holds(i) && ck[i] == nk[j]);
    first_free(&mut pairs, Step::Retag, &|i, j| ck[i] == nk[j]);
    // ---- 3 and 4: gap by gap between the pairs in order
    let kept = in_order(&pairs);
    let (mut ci, mut nj) = (0, 0);
    for (a, b) in kept.into_iter().chain([(n, m)]) {
        let free_c: Vec<usize> = (ci..a).filter(|&i| !used[i]).collect();
        let free_n: Vec<usize> = (nj..b).filter(|&j| pairs[j].is_none()).collect();
        fill_gap(cands, new, &free_c, &free_n, &mut pairs, &mut used);
        ci = a + 1;
        nj = b + 1;
    }
    pairs
}

/// The longest run of pairs in order in both lists: (candidate, new entry).
fn in_order(pairs: &[Option<(usize, Step)>]) -> Vec<(usize, usize)> {
    let list: Vec<(usize, usize)> = pairs.iter().enumerate().filter_map(|(j, p)| p.map(|(i, _)| (i, j))).collect();
    let mut best: Vec<(usize, Option<usize>)> = Vec::with_capacity(list.len());
    for k in 0..list.len() {
        let from = (0..k).filter(|&q| list[q].0 < list[k].0).max_by_key(|&q| best[q].0);
        best.push((from.map_or(1, |q| best[q].0 + 1), from));
    }
    let mut at = (0..list.len()).rev().max_by_key(|&k| best[k].0);
    let mut out = vec![];
    while let Some(k) = at {
        out.push(list[k]);
        at = best[k].1;
    }
    out.reverse();
    out
}

fn fill_gap(cands: &[Cand], new: &[Parsed], c: &[usize], m: &[usize], pairs: &mut [Option<(usize, Step)>], used: &mut [bool]) {
    if c.is_empty() || m.is_empty() {
        return;
    }
    if c.len() == m.len() {
        for (&i, &j) in c.iter().zip(m) {
            pairs[j] = Some((i, Step::Order));
            used[i] = true;
        }
        return;
    }
    if c.len() * m.len() > SIMILAR_MOST {
        return;
    }
    // ---- the alignment in order with the most likeness, each pair over the threshold
    let lc: Vec<Vec<char>> = c.iter().map(|&i| loose(&cands[i].words)).collect();
    let lm: Vec<Vec<char>> = m.iter().map(|&j| loose(&new[j].text)).collect();
    let alike = |a: usize, b: usize| -> f64 {
        let (x, y) = (&cands[c[a]], &new[m[b]]);
        // (an entry split in two by Enter: its first part keeps the text, the second stays unplaced)
        if b + 1 < m.len() && m[b + 1] == m[b] + 1 && x.layer.is_some() && !x.apart {
            let mut both = lm[b].clone();
            both.push(' ');
            both.extend(&lm[b + 1]);
            if both == lc[a] {
                return 1.0;
            }
        }
        // (an entry with no text yet, being typed: its words go on growing)
        if x.layer.is_none() && !x.words.is_empty() && (y.text.starts_with(&x.words) || x.words.starts_with(&y.text)) {
            return 1.0;
        }
        let s = similar_loose(&lc[a], &lm[b], SIMILAR);
        if s >= SIMILAR { s } else { 0.0 }
    };
    let scores: Vec<Vec<f64>> = (0..c.len()).map(|a| (0..m.len()).map(|b| alike(a, b)).collect()).collect();
    let mut dp = vec![vec![0f64; m.len() + 1]; c.len() + 1];
    for a in (0..c.len()).rev() {
        for b in (0..m.len()).rev() {
            let take = if scores[a][b] > 0.0 { scores[a][b] + dp[a + 1][b + 1] } else { 0.0 };
            dp[a][b] = take.max(dp[a + 1][b]).max(dp[a][b + 1]);
        }
    }
    let (mut a, mut b) = (0, 0);
    let (mut ga, mut gb) = (0, 0);
    let mut anchored = false;
    while a < c.len() && b < m.len() {
        if scores[a][b] > 0.0 && dp[a][b] == scores[a][b] + dp[a + 1][b + 1] {
            pairs[m[b]] = Some((c[a], Step::Similar));
            used[c[a]] = true;
            fill_gap(cands, new, &c[ga..a], &m[gb..b], pairs, used);
            anchored = true;
            a += 1;
            b += 1;
            ga = a;
            gb = b;
        } else if dp[a + 1][b] >= dp[a][b + 1] {
            a += 1;
        } else {
            b += 1;
        }
    }
    // (what's after the last similar one: with nothing similar in the gap, no guess at all)
    if anchored {
        fill_gap(cands, new, &c[ga..], &m[gb..], pairs, used);
    }
}

/// An item to letter, in reading order (detect's, page.py `script_order`): raw px.
#[derive(Deserialize, Clone, Debug)]
pub struct Item {
    pub n: u64,
    #[serde(rename = "box")]
    pub bx: [f64; 4],
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub lh: Option<f64>,
    /// The room its translation has at the raw's size (flow.item_room): up to `lines` lines of about `chars` letters.
    #[serde(default)]
    pub room: Option<Room>,
    /// What the OCR read on the raw there (a Latin raw): the source's words, to tell those left in a translation.
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Deserialize, Serialize, Clone, Copy, Debug)]
pub struct Room {
    pub lines: u64,
    pub chars: u64,
}

/// Of lines × chars, the letters a block of them holds, its lines broken between words (flow.ROOM_FULL).
const ROOM_FULL: f64 = 0.8;
impl Room {
    /// The room in words: "2 lines of 29".
    pub fn said(&self) -> String {
        format!("{} line{} of {}", self.lines, if self.lines == 1 { "" } else { "s" }, self.chars)
    }

    /// A room read from a doubtful measure, no fact: "4 lines of 1", or "29 lines of 42" for what the OCR reads as one word.
    pub fn doubtful(&self, read: Option<&str>) -> bool {
        let letters = read.map_or(0, |t| t.split_whitespace().collect::<Vec<_>>().join(" ").chars().count());
        self.chars < 3 || (letters > 0 && self.lines >= 2 && (self.lines * self.chars) as f64 * ROOM_FULL >= 5.0 * letters as f64)
    }

    /// How an agent reads it: its size, or that it's no measure.
    pub fn said_for(&self, read: Option<&str>) -> String {
        if self.doubtful(read) { format!("doubtful ({}, from a shaky reading): judge by the balloon", self.said()) } else { self.said() }
    }
}

/// The page's items to letter in reading order (written by detect beside its cache), none before detect ran.
pub fn items(page: &Page) -> Vec<Item> {
    let p = page.dir.join(".capikoma").join("detect").join(&page.chapter).join(format!("{}.order.json", page.page));
    std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| serde_json::from_value(v["items"].clone()).ok()).unwrap_or_default()
}

/// A text on the page now: its words and where it starts (PSD px).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextNow {
    pub words: String,
    pub top: f64,
    pub left: f64,
    /// As the PSD last had it, a point text (nothing wraps it): what its letters measure.
    pub set: Option<SetText>,
}

/// A point text's last saved layout: its box (PSD px), its lines, its letter size.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SetText {
    pub w: f64,
    pub h: f64,
    pub widest: usize,
    pub lines: usize,
    pub size: f64,
}

/// The text layers of a language now. `known`: false when nothing says which there are (no PSD read yet): no link is
/// taken for lost then.
#[derive(Clone, Debug, Default)]
pub struct Texts {
    pub known: bool,
    pub by_name: std::collections::HashMap<String, TextNow>,
    /// PSD px per raw px.
    pub scale: f64,
}

impl Texts {
    /// The text at `layer` of `lang_<lang>`.
    fn at(&self, layer: &str, lang: &str) -> Option<&TextNow> {
        self.by_name.get(layer.strip_prefix(&format!("lang_{lang}/"))?)
    }

    fn holds(&self, layer: &str, lang: &str) -> bool {
        !self.known || self.at(layer, lang).is_some()
    }
}

/// An op this long before the PSD's save may not be in it yet: the op's word stands until the next save.
const SAVE_SLACK_MS: f64 = 30_000.0;

/// The layers cache is written when the PSD is, a while after the live ops: the texts of a language are the cache's,
/// with the ops it can't have yet on top (liveops.rs `LayerNow`).
pub fn texts_now(page: &Page, lang: &str, live: &crate::liveops::LiveOps) -> Texts {
    let v: Value = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let mut t = Texts { known: !v.is_null(), scale: scale(page), ..Default::default() };
    for c in v["groups"][format!("lang_{lang}")]["children"].as_array().into_iter().flatten().filter(|c| c["kind"] == "Type") {
        let Some(name) = c["name"].as_str() else { continue };
        let b = |k: usize| c["bounds"][k].as_f64().unwrap_or(0.0);
        let words = c["text"].as_str().unwrap_or("").to_string();
        // (`point` comes with the PSD's next save; before it, only a fit breaks its lines)
        let point = c["point"].as_bool().unwrap_or(words.contains('\n'));
        let set = point.then(|| SetText { w: b(2), h: b(3), widest: widest(&words), lines: words.split('\n').count(), size: c["style"]["size"].as_f64().unwrap_or(0.0) }).filter(|s| s.w > 0.0 && s.h > 0.0 && s.widest > 0);
        t.by_name.insert(name.to_string(), TextNow { words, top: b(1), left: b(0), set });
    }
    let saved = v["psd_mtime"].as_f64().map_or(0.0, |s| s * 1000.0);
    let pre = format!("lang_{lang}/");
    for l in live.layers_now(&page.key()) {
        let Some(name) = l.path.strip_prefix(&pre) else { continue };
        if (l.at as f64) < saved - SAVE_SLACK_MS {
            continue;
        }
        if l.deleted {
            t.by_name.remove(name);
            continue;
        }
        t.known = true;
        match t.by_name.get_mut(name) {
            Some(x) => {
                if let Some(w) = &l.words {
                    x.words.clone_from(w);
                }
                if l.boxed {
                    x.set = None;
                }
            }
            None if l.made_text => {
                // (no shape yet said, or `point`: as its `create` measured it, or words new in it would go on one line)
                let set = l.made_set.filter(|_| !l.boxed).map(|m| SetText { w: m.w, h: m.h, widest: m.widest, lines: m.lines, size: m.size });
                t.by_name.insert(name.to_string(), TextNow { words: l.words.clone().unwrap_or_default(), top: l.top, left: l.left, set });
            }
            None => {}
        }
    }
    t
}

fn widest(words: &str) -> usize {
    words.split('\n').map(|l| l.chars().count()).max().unwrap_or(0)
}

/// Ways to break `text` into lines, 1 to 12 of them, balanced (page.py `wrap_options`; a hyphenated word stays whole).
fn wrap_options(text: &str) -> Vec<Vec<String>> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let total: usize = words.iter().map(|w| w.chars().count()).sum::<usize>() + words.len().saturating_sub(1);
    (1..=words.len().clamp(1, 12))
        .map(|k| {
            let each = total as f64 / k as f64;
            let (mut lines, mut cur) = (vec![], String::new());
            for w in &words {
                if !cur.is_empty() && (cur.chars().count() + 1 + w.chars().count()) as f64 > each * 1.15 && lines.len() < k - 1 {
                    lines.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(w);
            }
            lines.push(cur);
            lines
        })
        .collect()
}

/// New words in a text: how they sit in it. `text`: as they go in the op. `size`: smaller letters when nothing fits at
/// its size (new, was, line height of each, in PSD px). `dy`: the move that keeps its middle where it was.
#[derive(Debug, PartialEq)]
struct Fit {
    text: String,
    size: Option<(f64, f64, f64, f64)>,
    dy: f64,
}

/// The letter fit of a text with nothing to wrap it (a point text; a box or a shape reflows by itself): lines as its old
/// ones were wide if that fits, else what fits `room` (its balloon) with the biggest letters. Its letters measured on its
/// last saved layout, no font file here. An entry with its own line breaks keeps them.
fn fit_words(words: &str, now: &TextNow, room: Option<(f64, f64)>) -> Fit {
    let plain = || Fit { text: words.to_string(), size: None, dy: 0.0 };
    let Some(set) = &now.set else { return plain() };
    let (per_char, line_h) = (set.w / set.widest as f64, set.h / set.lines as f64);
    let (room_w, room_h) = room.unwrap_or((f64::MAX, f64::MAX));
    let (room_w, room_h) = (room_w.max(set.w), room_h.max(set.h));
    let shrink = |lines: &[String]| -> f64 {
        let w = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) as f64 * per_char;
        (room_w / w.max(1.0)).min(room_h / (lines.len() as f64 * line_h)).min(1.0)
    };
    let options = if words.contains('\n') { vec![words.split('\n').map(str::to_string).collect::<Vec<_>>()] } else { wrap_options(words) };
    // ---- as wide as it was, at its size; else the biggest letters
    let as_wide = options.iter().find(|l| l.iter().all(|x| x.chars().count() as f64 * per_char <= set.w * 1.1) && shrink(l) >= 1.0);
    let fits = options.iter().find(|l| shrink(l) >= 1.0);
    let best = as_wide.or(fits).or_else(|| options.iter().max_by(|a, b| shrink(a).total_cmp(&shrink(b)))).cloned().unwrap_or_default();
    let s = shrink(&best);
    let was = now.words.split('\n').count() as f64;
    Fit {
        text: best.join("\n"),
        size: (s < 0.98 && set.size > 0.0).then(|| (((set.size * s) * 10.0).round() / 10.0, set.size, ((line_h * s) * 10.0).round() / 10.0, line_h)),
        dy: ((was - best.len() as f64 * s) * line_h / 2.0).round(),
    }
}

/// A text's place in the page's reading order (the app's Textos list, textstyle.rs `reading_key`): the items in their
/// order, a text of no item after them, top to bottom.
fn reading_key(name: &str, t: &TextNow) -> (u8, u64, u64, i64, i64) {
    let frag = name.strip_prefix("fragment_").and_then(|r| {
        let mut it = r.split('_');
        Some((it.next()?.parse::<u64>().ok()?, it.next().and_then(|k| k.parse::<u64>().ok()).unwrap_or(0)))
    });
    match frag {
        Some((n, k)) => (0, n, k, 0, 0),
        None => (1, 0, 0, t.top as i64, t.left as i64),
    }
}

/// Each entry's item and layer now. A placed entry keeps its own (its item, or none as point text; no layer while its
/// text isn't on the page); the others take the items left in reading order, one each, and that item's first text
/// layer when a tool lettered it. A text taken from its entry is no one's by itself: its item and layer stay out of this.
fn links(s: &Stored, items: &[Item], texts: &Texts, lang: &str) -> Vec<(Option<u64>, Option<String>)> {
    // (a layer linked to an entry is that entry's: no other entry is placed by it)
    let linked: std::collections::HashSet<&str> = s.entries.iter().filter_map(|e| e.layer.as_deref()).chain(s.gone.iter().map(|g| g.layer.as_str())).collect();
    // (an entry pinned to an item takes it, one pinned to an item that takes no entry (in_art, rejected) none)
    let ns: std::collections::HashSet<u64> = items.iter().map(|it| it.n).collect();
    let taken: std::collections::HashSet<u64> = s.entries.iter().filter_map(|e| e.n.or(e.item)).chain(s.gone.iter().filter_map(|g| g.n)).collect();
    let mut free = items.iter().map(|it| it.n).filter(|n| !taken.contains(n));
    s.entries
        .iter()
        .map(|e| {
            let n = if e.n.is_some() || e.layer.is_some() {
                e.n
            } else if let Some(k) = e.item {
                ns.contains(&k).then_some(k)
            } else {
                free.next()
            };
            let layer = match &e.layer {
                Some(l) => Some(l.clone()).filter(|l| texts.holds(l, lang)),
                None => n.map(|n| format!("lang_{lang}/fragment_{n}_1")).filter(|l| texts.at(l, lang).is_some() && !linked.contains(l.as_str())),
            };
            (n, layer)
        })
        .collect()
}

/// N of a `group/fragment_N_K` layer (or of a bare name).
pub(crate) fn fragment_n(layer: &str) -> Option<u64> {
    let name = layer.rsplit('/').next()?;
    let (n, k) = name.strip_prefix("fragment_")?.split_once('_')?;
    k.parse::<u64>().ok()?;
    n.parse().ok()
}

/// The next fragment number the page has not used in any group (layers cache) nor any item: a text placed out of every item takes
/// it, the name the save would give it (page.py merge_kit renames a text not named `fragment_N_K`).
fn next_fragment(page: &Page) -> u64 {
    let v: Value = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let groups = v["groups"].as_object().into_iter().flat_map(|g| g.values());
    let used = groups.flat_map(|g| g["children"].as_array().into_iter().flatten()).filter_map(|c| fragment_n(c["name"].as_str()?));
    // (above the items' numbers too: one not cleaned yet keeps its own)
    used.chain(items(page).iter().map(|it| it.n)).max().unwrap_or(0) + 1
}

/// Spanish words that take their accent in context, the common pairs (QP4 yeo p002's «SE DE CUENTA» for «se dé
/// cuenta»): dé after se/que/le, él and sí before a stop, tú before a stop or a verb in -s, más, and qué, cómo, dónde...
/// opening a question or exclamation. A cheap check, said as a note -> ([(as written, as it should be)], the text
/// corrected).
pub fn accents_es(text: &str) -> (Vec<(String, String)>, String) {
    let cs: Vec<char> = text.chars().collect();
    let mut words = vec![];
    let mut i = 0;
    while i < cs.len() {
        if cs[i].is_alphabetic() {
            let s0 = i;
            while i < cs.len() && cs[i].is_alphabetic() {
                i += 1;
            }
            words.push((s0, i));
        } else {
            i += 1;
        }
    }
    let low = |(a, b): (usize, usize)| cs[a..b].iter().collect::<String>().to_lowercase();
    let blank = |a: usize, b: usize| cs[a..b].iter().all(|c| c.is_whitespace());
    let mut fixes = vec![];
    for (k, &(a, b)) in words.iter().enumerate() {
        let w = low((a, b));
        let prev = (k > 0).then(|| words[k - 1]).filter(|&(_, pe)| blank(pe, a)).map(low);
        let next = words.get(k + 1).filter(|&&(ns, _)| blank(b, ns)).map(|&x| low(x));
        let after = cs[b..].iter().find(|c| !c.is_whitespace()).copied();
        // (a stop after it: punctuation or the end, never a trailing «…»: «Y EL…» trails off)
        let stop = after.map_or(true, |c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':')) && !cs[b..].iter().collect::<String>().trim_start().starts_with("...");
        let opens = cs[..a].iter().rev().find(|c| !c.is_whitespace()).map_or(false, |c| matches!(c, '¿' | '¡'));
        let to = match w.as_str() {
            // (se de: always «se dé» or «sé de»; que/le de: before what one gives, never «lo que de verdad»)
            "de" if prev.as_deref() == Some("se") && next.is_some() => "dé",
            "de" if matches!(prev.as_deref(), Some("que" | "le"))
                && matches!(next.as_deref(), Some("cuenta" | "tiempo" | "miedo" | "igual" | "gracias" | "permiso" | "un" | "una" | "el" | "la" | "lo" | "los" | "las")) =>
            {
                "dé"
            }
            "el" if stop && prev.is_some() => "él",
            "tu" if stop || next.as_deref().map_or(false, |n| n.ends_with('s') && n.chars().count() > 2) => "tú",
            "mas" => "más",
            "si" if stop && after != Some(',') => "sí",
            "que" | "como" | "donde" | "cuando" | "quien" | "cual" | "cuanto" | "cuanta" | "cuantos" | "cuantas" if opens => match w.as_str() {
                "que" => "qué",
                "como" => "cómo",
                "donde" => "dónde",
                "cuando" => "cuándo",
                "quien" => "quién",
                "cual" => "cuál",
                "cuanto" => "cuánto",
                "cuanta" => "cuánta",
                "cuantos" => "cuántos",
                _ => "cuántas",
            },
            _ => continue,
        };
        let was: String = cs[a..b].iter().collect();
        let up = was.chars().all(|c| !c.is_lowercase());
        let first = was.chars().next().map_or(false, char::is_uppercase);
        let to = if up {
            to.to_uppercase()
        } else if first {
            to.chars().take(1).flat_map(char::to_uppercase).chain(to.chars().skip(1)).collect()
        } else {
            to.to_string()
        };
        fixes.push((a, b, was, to));
    }
    let mut out = String::new();
    let mut at = 0;
    for (a, b, _, to) in &fixes {
        out.extend(&cs[at..*a]);
        out.push_str(to);
        at = *b;
    }
    out.extend(&cs[at..]);
    (fixes.into_iter().map(|(_, _, w, t)| (w, t)).collect(), out)
}

/// Common English words no Spanish text uses (pipeline/psd/english.txt, review.py reads the same): one of them, also on
/// the raw at that item, is a word left untranslated.
fn english(w: &str) -> bool {
    include_str!("../pipeline/psd/english.txt").lines().filter(|l| !l.starts_with('#')).any(|l| l.split_whitespace().any(|x| x == w))
}

/// A laugh written the English way: HA HA, FU WA HA HA HA, MWAHAHA, HEHE (Spanish laughs with J: ¡JA, JA!, ¡MUAJAJA!).
pub fn english_laugh(text: &str) -> Option<String> {
    let words = words_lower(text);
    let syl = |w: &str| -> usize {
        // (its last letters a run of ha, he, ho or hi: MWAHAHA's 2, HAHAHA's 3)
        let b = w.as_bytes();
        let mut k = b.len();
        let mut n = 0;
        while k >= 2 && b[k - 2] == b'h' && matches!(b[k - 1], b'a' | b'e' | b'o' | b'i') {
            k -= 2;
            n += 1;
        }
        if k > 0 && !(k <= 4 && w[..k].chars().all(|c| "mwbfuan".contains(c))) { 0 } else { n }
    };
    let alone = |w: &str| matches!(w, "ha" | "he" | "ho" | "hah" | "heh");
    let run = words.windows(2).any(|p| alone(&p[0]) && alone(&p[1]) && p[0][..2] == p[1][..2]);
    (run || words.iter().any(|w| syl(w) >= 2)).then(|| words.iter().filter(|w| alone(w) || syl(w) >= 1).cloned().collect::<Vec<_>>().join(" "))
}

fn words_lower(text: &str) -> Vec<String> {
    // (a word the lettering broke over two lines is one: PARTI- CIPANTES)
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ").replace("- ", "");
    joined.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// The raw's English words left in a translated entry: common English words that are also on the raw at its item, the
/// work's names and terms apart (Steel Ball Run). On 477 approved texts it called only such a name.
pub fn english_left(text: &str, raw: &str, names: &std::collections::HashSet<String>) -> Vec<String> {
    // (the OCR often loses the spaces: "LET'STRYAFEWTHINGSTO")
    let on_raw = words_lower(raw).concat();
    let mut out: Vec<String> = vec![];
    // (a word cut or drawn out with a hyphen is one word: HER-MANO is no «her»)
    let joined = text.split_whitespace().collect::<Vec<_>>().join(" ").replace("- ", "");
    let whole: Vec<String> = joined.split(|c: char| !c.is_alphabetic() && c != '-').map(|w| w.replace('-', "")).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect();
    for w in whole {
        if english(&w) && on_raw.contains(&w) && !names.contains(&w) && !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

/// The ¡ and ¿ a page's entries lack, in reading order: (entry's place, what's wrong). A sentence may open in one balloon
/// and close in the next; a balloon of marks alone («!», «?») is no sentence, but text all the same (¡!, ¿?); a stammer's second
/// opener («¿DÓ... ¿DÓNDE?») is rare enough to say and move on.
pub fn marks_es(texts: &[(usize, &str)]) -> Vec<(usize, String)> {
    let mut out = vec![];
    for (open, close) in [('¡', '!'), ('¿', '?')] {
        // (each entry's openers still waiting; two balloons on is as far as a sentence goes: «¡AAGH, ¿POR QUÉ?» never
        // closes on the ! of a shout further down)
        let mut waiting: Vec<(usize, usize)> = vec![];
        let mut at = 0;
        for &(k, text) in texts {
            if !text.chars().any(char::is_alphabetic) {
                // (a balloon of marks alone is text too, the Spanish way: ¡!, ¿?, ¡¿?!)
                if text.contains(close) && !text.contains(open) && (close == '!' || !text.contains('!') || text.contains('¡')) {
                    out.push((k, format!("marks alone go the Spanish way too: {}", if text.contains('!') && text.contains('?') { "¡¿?!".to_string() } else { format!("{open}{close}") })));
                }
                continue;
            }
            let (mut mine, mut lacks) = (0usize, false);
            for c in text.chars() {
                if c == open {
                    mine += 1;
                } else if c == close {
                    if mine > 0 {
                        mine -= 1;
                    } else if let Some(w) = waiting.iter_mut().rev().find(|w| w.1 > 0 && at - w.0 <= 2) {
                        w.1 -= 1;
                    } else {
                        lacks = true;
                    }
                }
            }
            if lacks {
                out.push((k, format!("a closing {close} with no {open}: open it (a shouted question is ¡¿…?!)")));
            }
            waiting.push((at, mine));
            for w in waiting.iter().filter(|w| w.1 > 0 && at - w.0 == 2) {
                out.push((texts_key(texts, w.0), format!("a {open} never closed by a {close}")));
            }
            at += 1;
        }
        for w in waiting.iter().filter(|w| w.1 > 0 && at - 1 - w.0 < 2) {
            out.push((texts_key(texts, w.0), format!("a {open} never closed by a {close}")));
        }
    }
    out.sort_by_key(|x| x.0);
    out
}

/// The place in `texts` of the at-th entry that has words.
fn texts_key(texts: &[(usize, &str)], at: usize) -> usize {
    texts.iter().filter(|(_, t)| t.chars().any(char::is_alphabetic)).nth(at).map_or(0, |x| x.0)
}

fn plain(word: &str) -> String {
    word.chars().map(unaccent).collect::<String>().to_lowercase()
}

/// One letter apart: changed, added or lost.
fn one_apart(a: &[char], b: &[char]) -> bool {
    match a.len() as i64 - b.len() as i64 {
        0 => a.iter().zip(b).filter(|(x, y)| x != y).count() == 1,
        1 => one_more(a, b),
        -1 => one_more(b, a),
        _ => false,
    }
}

fn one_more(long: &[char], short: &[char]) -> bool {
    let i = long.iter().zip(short).take_while(|(x, y)| x == y).count();
    long[i + 1..] == short[i..]
}

/// A word of this entry one letter from a name the work already spells, the name's first letter the same (`Mello`,
/// `Melo`), 5 letters or more; (word, name). No approved page of 38 has one.
pub fn name_two_ways(text: &str, names: &std::collections::HashSet<String>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    for w in words_lower(text) {
        let cw: Vec<char> = plain(&w).chars().collect();
        if cw.len() < 5 || names.contains(&w) {
            continue;
        }
        let plural = |a: &[char], b: &[char]| a.len() == b.len() + 1 && a.last() == Some(&'s') && a[..b.len()] == *b;
        for name in names {
            let cn: Vec<char> = plain(name).chars().collect();
            if cn.len() >= 5 && cn[0] == cw[0] && one_apart(&cw, &cn) && !plural(&cw, &cn) && !plural(&cn, &cw) && !out.iter().any(|(x, _)| *x == w) {
                out.push((w.clone(), name.clone()));
            }
        }
    }
    out.sort();
    out
}

/// A page's words for whoever translates the next one: its guion as written (tags, `#` notes on who speaks), else, for a
/// page lettered by hand, its texts in reading order. Empty when it has neither.
pub fn page_words(page: &Page, lang: &str, live: &crate::liveops::LiveOps) -> String {
    let s = load(page, lang);
    if !s.entries.is_empty() {
        return s.text;
    }
    let texts = texts_now(page, lang, live);
    let mut all: Vec<(&String, &TextNow)> = texts.by_name.iter().collect();
    all.sort_by_key(|(name, t)| reading_key(name, t));
    all.iter().map(|(_, t)| t.words.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n\n")
}

/// A page's text as it stands, for the chapter translator's pages before: each guion entry in the guion's format
/// with the words lettered for it where it is on the page (a person's edit there wins), and the texts no entry holds
/// in reading order. -> (text, whether anything of it is lettered); None when the page has neither.
pub fn lettered_words(page: &Page, lang: &str, live: &crate::liveops::LiveOps) -> Option<(String, bool)> {
    let s = load(page, lang);
    let texts = texts_now(page, lang, live);
    let one = |w: &str| w.split_whitespace().collect::<Vec<_>>().join(" ");
    let now = links(&s, &items(page), &texts, lang);
    let mut rows = vec![];
    let mut held = std::collections::HashSet::new();
    let mut lettered = false;
    for (e, (n, layer)) in s.entries.iter().zip(&now) {
        let on_page = layer.as_deref().and_then(|l| texts.at(l, lang));
        if let Some(l) = layer {
            held.insert(l.clone());
        }
        lettered |= on_page.is_some();
        let words = on_page.map_or_else(|| one(&e.text), |t| one(&t.words));
        rows.push(format!("{}{}: {words}", n.map(|n| format!("{n}| ")).unwrap_or_default(), e.tag));
    }
    let mut free: Vec<(&String, &TextNow)> = texts.by_name.iter().filter(|(name, _)| !held.contains(&format!("lang_{lang}/{name}"))).collect();
    free.sort_by_key(|(name, t)| reading_key(name, t));
    for (name, t) in free {
        lettered = true;
        rows.push(format!("{}TEXTO: {}", fragment_n(name).map(|n| format!("{n}| ")).unwrap_or_default(), one(&t.words)));
    }
    (!rows.is_empty()).then(|| (rows.join("\n\n"), lettered))
}

/// The names the work already spells, lower case: its glossary's words where the term reads the same translated, and what the chapter's other guiones kept from their raws (5 letters or more, not common English).
pub fn names_known(page: &Page, lang: &str) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    let rules = std::fs::read_to_string(page.dir.join("rules.yaml")).unwrap_or_default();
    let v: Value = serde_yaml::from_str::<serde_yaml::Value>(&rules).ok().and_then(|y| serde_json::to_value(y).ok()).unwrap_or(Value::Null);
    for g in v["glosario"].as_array().into_iter().flatten() {
        // (a term translated is no name: RACE is CARRERA, and CARRERAS is no misspelling of it)
        let t = if g["traduccion"].is_string() { &g["traduccion"] } else { &g["traduccion"][lang] };
        let (o, t) = (words_lower(g["original"].as_str().unwrap_or_default()), words_lower(t.as_str().unwrap_or_default()));
        if o == t {
            out.extend(o);
        }
    }
    let dir = page.dir.join(".capikoma").join("detect").join(&page.chapter);
    let scripts = page.dir.join(".capikoma").join("script").join(&page.chapter);
    let suffix = format!(".{lang}.json");
    for f in std::fs::read_dir(&scripts).into_iter().flatten().flatten() {
        let name = f.file_name().to_string_lossy().to_string();
        let Some(other) = name.strip_suffix(&suffix).filter(|o| *o != page.page) else { continue };
        let Some(s) = std::fs::read(f.path()).ok().and_then(|b| serde_json::from_slice::<Stored>(&b).ok()) else { continue };
        let raw: String = std::fs::read(dir.join(format!("{other}.order.json")))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .map(|o| o["items"].as_array().into_iter().flatten().flat_map(|it| words_lower(it["text"].as_str().unwrap_or_default())).collect())
            .unwrap_or_default();
        for e in &s.entries {
            out.extend(words_lower(&e.text).into_iter().filter(|w| w.chars().count() >= 5 && raw.contains(w.as_str()) && !english(&w)));
        }
    }
    out
}

/// What code can see wrong in a page's guion, before lettering it: the raw's English left, ¡ and ¿, a name spelled two
/// ways, a tag the work doesn't have. Each `{item?, kind, why}`. Spanish only: the marks and the English are its own.
fn checks(lang: &str, rows: &[(Option<u64>, &str, &str, Option<&str>, bool)], names: &std::collections::HashSet<String>) -> Vec<Value> {
    let mut out: Vec<(usize, Value)> = vec![];
    let at = |k: usize| rows[k].0.map_or(Value::Null, |n| json!(n));
    for (k, (_, tag, text, raw, known)) in rows.iter().enumerate() {
        if !known {
            out.push((k, json!({"item": at(k), "kind": "tag", "why": format!("the work has no tag {tag}: use one of its tags, or add it first (`PUT tags`) if it is a new role")})));
        }
        if lang != "es" {
            continue;
        }
        let sound = norm_tag(tag) == "SFX";
        if let Some(laugh) = english_laugh(text) {
            // (a laugh is words like any other, a sound's too: p012's FU WA HA HA HA HA!! was lettered as the raw has it)
            out.push((k, json!({"item": at(k), "kind": "english", "why": format!("a laugh the English way: {laugh}. Spanish laughs with J: HA HA → ¡JA, JA!, FU WA HA HA → ¡FU WA JA JA!, MWAHAHA → ¡MUAJAJA!, HEHE → JEJE")})));
        } else if let Some(raw) = raw.filter(|_| !sound) {
            let left = english_left(text, raw, names);
            if !left.is_empty() {
                out.push((k, json!({"item": at(k), "kind": "english", "why": format!("the raw's English left in it: {}. Translate it, unless it is a name (then add it: `POST glossary`)", left.join(", "))})));
            }
        }
        for (w, name) in name_two_ways(text, names) {
            out.push((k, json!({"item": at(k), "kind": "name", "why": format!("«{w}» is one letter from «{name}», how the work spells it: the same name? Spell it one way")})));
        }
    }
    if lang == "es" {
        let spoken: Vec<(usize, &str)> = rows.iter().enumerate().filter(|(_, r)| norm_tag(r.1) != "SFX").map(|(k, r)| (k, r.2)).collect();
        for (k, why) in marks_es(&spoken) {
            out.push((k, json!({"item": at(k), "kind": "marks", "why": why})));
        }
    }
    out.sort_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// The guion as the API answers it: {text, lang, version, by, at, entries: [{id, tag, text, n, layer, item?, why?,
/// room?, unknown?, edited?, layer_text?}], items: [{n, box, room?}], base_version, checks?}.
pub fn view(page: &Page, lang: &str, s: &Stored, tag_names: &[String], live: &crate::liveops::LiveOps) -> Value {
    let texts = texts_now(page, lang, live);
    let known: std::collections::HashSet<String> = tag_names.iter().map(|t| norm_tag(t)).collect();
    let all = items(page);
    let links_now = links(s, &all, &texts, lang);
    let names = if lang == "es" { names_known(page, lang) } else { Default::default() };
    let rows: Vec<(Option<u64>, &str, &str, Option<&str>, bool)> = s
        .entries
        .iter()
        .zip(&links_now)
        .map(|(e, (n, _))| (*n, e.tag.as_str(), e.text.as_str(), n.and_then(|n| all.iter().find(|it| it.n == n)).and_then(|it| it.text.as_deref()), known.contains(&norm_tag(&e.tag))))
        .collect();
    let found = checks(lang, &rows, &names);
    let entries: Vec<Value> = s
        .entries
        .iter()
        .zip(links_now.clone())
        .map(|(e, (n, layer))| {
            let mut v = json!({"id": e.id, "tag": e.tag, "text": e.text, "n": n, "layer": layer});
            // (a person changed its style by hand: a tool's lettering isn't asked about until then)
            if e.styled {
                v["styled"] = json!(true);
            }
            if let Some(k) = e.item {
                v["item"] = json!(k);
                if n.is_none() && e.layer.is_none() {
                    v["why"] = json!(format!("item {k} takes no entry (drawn in the art, rejected, or no such item): not lettered"));
                }
            }
            // (the room its item has at the raw's size, said before page_auto letters it)
            if let Some(r) = n.and_then(|n| all.iter().find(|it| it.n == n)).and_then(|it| it.room) {
                let read = n.and_then(|n| all.iter().find(|it| it.n == n)).and_then(|it| it.text.as_deref());
                v["room"] = json!(r.said_for(read));
                v["letters"] = json!(e.text.split_whitespace().collect::<Vec<_>>().join(" ").chars().count());
            }
            if !known.contains(&norm_tag(&e.tag)) {
                v["unknown"] = json!(true);
            }
            if lang == "es" {
                let (got, fixed) = accents_es(&e.text);
                if !got.is_empty() {
                    let said: Vec<String> = got.iter().map(|(w, t)| format!("{w} → {t}")).collect();
                    v["accents"] = json!(format!("check its accents ({}): the entry corrected, if you meant that: {fixed}", said.join(", ")));
                }
            }
            if e.edited {
                v["edited"] = json!(true);
            }
            let now = layer.as_deref().and_then(|l| texts.at(l, lang));
            if let Some(t) = now.filter(|t| e.edited && norm_text(&t.words) != norm_text(&e.text)) {
                v["layer_text"] = json!(t.words);
            }
            v
        })
        .collect();
    // (where a paste lands, for the browser to name the text as the save would: the items in PSD px, the next number)
    let sc = scale(page);
    let its: Vec<Value> = items(page)
        .iter()
        .map(|it| {
            let b = [it.bx[0] * sc, it.bx[1] * sc, (it.bx[2] - it.bx[0]) * sc, (it.bx[3] - it.bx[1]) * sc].map(f64::round);
            let mut v = json!({"n": it.n, "box": b, "kind": it.kind});
            if let Some(r) = it.room {
                v["room"] = json!(r);
            }
            v
        })
        .collect();
    let mut out = serde_json::Map::new();
    // (what code sees wrong in the words, as near the top: a reader who stops after the first fields still has them)
    if !found.is_empty() {
        out.insert("checks".into(), json!(found));
    }
    if let Value::Object(m) = json!({"text": s.text, "lang": lang, "version": s.version, "base_version": s.version, "by": s.by, "at": s.at, "entries": entries,
           "items": its, "next_n": next_fragment(page)}) {
        out.extend(m);
    }
    // (what no entry holds, for an agent to read: the app sees it on the page)
    let held: std::collections::HashSet<String> = out["entries"].as_array().into_iter().flatten().filter_map(|e| e["layer"].as_str().map(str::to_string)).collect();
    let mut free: Vec<(&String, &TextNow)> = texts.by_name.iter().filter(|(name, _)| !held.contains(&format!("lang_{lang}/{name}"))).collect();
    free.sort_by_key(|(name, t)| reading_key(name, t));
    if s.version > 0 && !free.is_empty() {
        out.insert("without_entry".into(), json!(free.iter().map(|(name, t)| json!({"layer": format!("lang_{lang}/{name}"), "text": t.words})).collect::<Vec<_>>()));
    }
    Value::Object(out)
}

/// Words compared without case or how the lines break (a layer's words were cased by its tag, broken by Capishot).
fn norm_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// What a write did: the guion now, the notice when it overwrote someone else's version, the ops for the layers that
/// follow their entries, what it did by a guess.
pub struct Wrote {
    pub stored: Stored,
    pub notice: Option<Value>,
    pub follow: Vec<Value>,
    pub guessed: Option<Guessed>,
}

/// Texts that took new words by a guess, or links made on purpose.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Guessed {
    /// Texts whose words changed by similar words, by order, or by a link.
    pub texts: usize,
    /// "similar", "order", "similar+order", or "link".
    pub step: String,
    /// The version Deshacer works from: one click puts back the guion and the page's words.
    pub undo: Option<u64>,
}

/// An entry linked or unlinked by hand: `entry`, its place among the text's entries; `layer` none to unlink.
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Link {
    pub entry: usize,
    #[serde(default)]
    pub layer: Option<String>,
}

/// What a write asks.
#[derive(Default)]
pub struct Asked<'a> {
    pub text: &'a str,
    /// Each entry's pin, in the order of the text's entries (notes aside): the item it is for, or none. Not said (an older
    /// app, an agent's text alone): each entry keeps the pin of the one it was before.
    pub pins: Option<&'a [Option<u64>]>,
    pub base: Option<u64>,
    /// Entry id -> its layer ("group/name"), null to unlink: a paste on the page or its undo. The layer has its words.
    pub placed: Option<&'a serde_json::Map<String, Value>>,
    /// Links by hand, after the rest: the guion's words win.
    pub link: &'a [Link],
    /// A tag changed here by a chip or its Ctrl+Z: the caller gave the text its look, what differs included.
    pub keep_look: bool,
    /// An agent's whole replace: Deshacer takes it back, guess or not.
    pub way_back: bool,
}

/// One write at a time: each reads the store as it is then and leaves it whole.
static WRITES: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A tag's look as a `style` op: what makes a text that tag's (an automatic size stays each text's own).
fn tag_style(tag: &Tag, font_family: &dyn Fn(&str) -> Option<String>) -> Value {
    let mut st = json!({"color": tag.color, "fauxBold": tag.bold, "fauxItalic": tag.italic, "stroke": {"width": tag.stroke.width, "color": tag.stroke.color}});
    // (said only when it has one: a tag with neither needs no look at the layer's effects)
    if tag.gradient.is_some() {
        st["gradient"] = json!(tag.gradient);
    }
    if tag.shadow.is_some() {
        st["shadow"] = json!(tag.shadow);
    }
    for (k, v) in tag_extra(tag) {
        st[k] = v;
    }
    if let Some(pt) = tag.size.as_f64() {
        st["size"] = json!(pt);
    }
    if let Some(f) = (!tag.font.is_empty()).then(|| font_family(&tag.font)).flatten() {
        st["font"] = json!(f);
    }
    st
}

/// What a tag says besides its outline, gradient and shadow, as a `style` op says it: only what isn't the plain text's.
fn tag_extra(tag: &Tag) -> Vec<(&'static str, Value)> {
    let mut out = vec![];
    if let Some(s) = tag.stroke2.as_ref().filter(|s| s["width"].as_f64().is_some_and(|w| w > 0.0)) {
        out.push(("stroke2", s.clone()));
    }
    if let Some(g) = tag.glow.as_ref().filter(|g| g.is_object()) {
        out.push(("glow", g.clone()));
    }
    if let Some(o) = tag.opacity.filter(|o| *o < 99.5) {
        out.push(("opacity", json!(o)));
    }
    if tag.vertical == Some(true) {
        out.push(("orientation", json!("vertical")));
    }
    out
}

/// The same four keys with what a tag that says none of them means: no second outline, no glow, whole, horizontal.
fn extra_said(tag: Option<&Tag>) -> [(&'static str, Value); 4] {
    let said: std::collections::HashMap<&str, Value> = tag.map(tag_extra).unwrap_or_default().into_iter().collect();
    let k = |key: &'static str, none: Value| (key, said.get(key).cloned().unwrap_or(none));
    [k("stroke2", json!({"width": 0, "color": "#000000"})), k("glow", Value::Null), k("opacity", json!(100.0)), k("orientation", json!("horizontal"))]
}

/// An entry's tag changed from `old` to `new` (`old`: none the work has yet): what its text takes, as a `style` op with `from`:
/// each value still what the old one says takes the new one's, the rest are the text's own (its fitted size among them). A
/// tag with nothing to say of a font or a size said what a text with no tag gets: Capishot's Inter at 12 pt.
fn tag_follow(old: Option<&Tag>, new: &Tag, font_family: &dyn Fn(&str) -> Option<String>) -> Value {
    let case = |t: Option<&Tag>| if t.is_some_and(|t| t.case == "MAYÚSCULAS") { "all" } else { "normal" };
    let align = |t: Option<&Tag>| t.map_or("center", |t| if t.align.is_empty() { "center" } else { t.align.as_str() }).to_string();
    let mut to = tag_style(new, font_family);
    to["caps"] = json!(case(Some(new)));
    to["align"] = json!(align(Some(new)));
    let family = old.filter(|t| !t.font.is_empty()).and_then(|t| font_family(&t.font)).unwrap_or_else(|| "Inter".to_string());
    let from = json!({
        "color": old.map_or("#000000", |t| t.color.as_str()),
        "fauxBold": old.is_some_and(|t| t.bold),
        "fauxItalic": old.is_some_and(|t| t.italic),
        "stroke": old.map_or(json!({"width": 0, "color": "#ffffff"}), |t| json!({"width": t.stroke.width, "color": t.stroke.color})),
        "size": old.and_then(|t| t.size.as_f64()).unwrap_or(12.0),
        "font": family,
        "caps": case(old),
        "align": align(old),
    });
    let mut from = from;
    // (the change of one, from none or to none: what the old one said, what the new one says)
    for (k, a, b) in [("gradient", old.and_then(|t| t.gradient.clone()), new.gradient.clone()), ("shadow", old.and_then(|t| t.shadow.clone()), new.shadow.clone())] {
        if a != b {
            to[k] = json!(b);
            from[k] = json!(a);
        } else if let Some(m) = to.as_object_mut() {
            m.remove(k);
        }
    }
    for ((k, a), (_, b)) in extra_said(old).into_iter().zip(extra_said(Some(new))) {
        if a != b {
            to[k] = b;
            from[k] = a;
        } else if let Some(m) = to.as_object_mut() {
            m.remove(k);
        }
    }
    to["from"] = from;
    to
}

/// The candidates of a write, in the guion's order: the entries of the last one (with the link each has now), what left
/// the guion, and any text of the language no one holds, each where the page's reading order puts it.
fn candidates(old: &Stored, its: &[Item], texts: &Texts, lang: &str) -> Vec<Cand> {
    let now = links(old, its, texts, lang);
    let mut out: Vec<Cand> = old
        .entries
        .iter()
        .zip(&now)
        .map(|(e, (n, layer))| Cand {
            id: e.id.clone(),
            tag: e.tag.clone(),
            words: e.text.clone(),
            layer: layer.clone(),
            n: if layer.is_some() { *n } else { e.n.filter(|_| e.layer.is_none()) },
            item: e.item,
            edited: e.edited && layer.is_some(),
            styled: e.styled,
            live: true,
            apart: false,
        })
        .collect();
    let mut gone: Vec<&Gone> = old.gone.iter().filter(|g| texts.holds(&g.layer, lang)).collect();
    gone.sort_by_key(|g| g.at);
    for g in gone {
        let name = g.layer.strip_prefix(&format!("lang_{lang}/")).unwrap_or(&g.layer);
        // (a text no entry ever had is as its words are now)
        let words = if g.tag.is_empty() { texts.by_name.get(name).map_or_else(|| g.text.clone(), |t| t.words.clone()) } else { g.text.clone() };
        let c = Cand { id: g.id.clone(), tag: g.tag.clone(), words, layer: Some(g.layer.clone()), n: g.n, item: None, edited: g.edited, styled: false, live: false, apart: g.apart };
        out.insert(g.at.min(out.len()), c);
    }
    let held: std::collections::HashSet<String> = out.iter().filter_map(|c| c.layer.clone()).collect();
    let rank = |layer: &str| -> Option<(u8, u64, u64, i64, i64)> {
        let name = layer.strip_prefix(&format!("lang_{lang}/"))?;
        Some(reading_key(name, texts.by_name.get(name)?))
    };
    let mut free: Vec<(&String, &TextNow)> = texts.by_name.iter().filter(|(name, _)| !held.contains(&format!("lang_{lang}/{name}"))).collect();
    free.sort_by_key(|(name, t)| reading_key(name, t));
    let its_n: std::collections::HashSet<u64> = its.iter().map(|it| it.n).collect();
    for (name, t) in free {
        let key = reading_key(name, t);
        let at = out.iter().rposition(|c| c.layer.as_deref().and_then(rank).is_some_and(|r| r <= key)).map_or(0, |k| k + 1);
        let n = fragment_n(name).filter(|n| its_n.contains(n));
        out.insert(at, Cand { layer: Some(format!("lang_{lang}/{name}")), words: t.words.clone(), n, ..Cand::default() });
    }
    out
}

/// One write worked out, nothing kept yet (pure: the table of cases runs this).
#[allow(clippy::too_many_arguments)]
pub(crate) fn work_out(old: &Stored, lang: &str, ask: &Asked, tags: &[Tag], its: &[Item], texts: &Texts, by: &str, at: u64, font_family: &dyn Fn(&str) -> Option<String>) -> Wrote {
    let names: Vec<String> = tags.iter().map(|t| t.name.clone()).collect();
    let notice = stale(old, ask.base, by, lang);
    let parsed: Vec<Parsed> = parse(ask.text, &names).into_iter().filter(|p| !p.note).collect();
    let mut next = old.next.max(old.entries.len() as u64);
    let cands = candidates(old, its, texts, lang);
    let pairs = reconcile(&cands, &parsed);
    let item_ns: std::collections::HashSet<u64> = its.iter().map(|it| it.n).collect();
    let tag_of = |name: &str| tags.iter().find(|t| norm_tag(&t.name) == norm_tag(name));
    let cased = |name: &str, words: &str| tag_of(name).map_or_else(|| words.to_string(), |t| t.cased(words));
    let name_of = |layer: &str| layer.strip_prefix(&format!("lang_{lang}/")).map(str::to_string);
    let mut used = vec![false; cands.len()];
    for (i, _) in pairs.iter().flatten() {
        used[*i] = true;
    }
    // (the room a text's item has, its box less a balloon's margin as a paste takes it)
    let room_of = |layer: &str| -> Option<(f64, f64)> {
        let n = fragment_n(layer)?;
        let it = its.iter().find(|it| it.n == n)?;
        let (sc, inset) = (if texts.scale > 0.0 { texts.scale } else { 1.0 }, if it.kind == "balloon" { 0.14 } else { 0.0 });
        Some(((it.bx[2] - it.bx[0]) * sc * (1.0 - 2.0 * inset), (it.bx[3] - it.bx[1]) * sc * (1.0 - 2.0 * inset)))
    };
    // (new words in a text, as they fit it, and the way back)
    let say = |layer: &str, words: &str, follow: &mut Vec<Value>, also: &mut Vec<Value>| {
        // (the guion's **bold** and *italic* marks are no letters: the agent tools set their style, pipeline script.split_marks)
        let plain = strip_marks(words);
        let words = plain.as_str();
        let now = name_of(layer).and_then(|n| texts.by_name.get(&n).cloned()).unwrap_or_default();
        let f = fit_words(words, &now, room_of(layer));
        // (`keep_look`: the words alone, as written; a text someone sized and placed by hand keeps its size, leading and place)
        if ask.keep_look {
            follow.push(json!({"layer": layer, "kind": "text", "data": {"text": words, "guion": true}}));
            return;
        }
        follow.push(json!({"layer": layer, "kind": "text", "data": {"text": f.text, "guion": true}}));
        if let Some((size, was, lead, lead_was)) = f.size {
            follow.push(json!({"layer": layer, "kind": "style", "data": {"size": size, "leading": lead}}));
            also.push(json!({"layer": layer, "kind": "style", "data": {"size": was, "leading": lead_was}}));
        }
        if f.dy != 0.0 {
            follow.push(json!({"layer": layer, "kind": "props", "data": {"dy": f.dy}}));
            also.push(json!({"layer": layer, "kind": "props", "data": {"dy": -f.dy}}));
        }
    };
    let mut also: Vec<Value> = vec![];
    let words_on_page = |layer: &str, fallback: String| name_of(layer).and_then(|n| texts.by_name.get(&n).map(|t| t.words.clone())).unwrap_or(fallback);
    let mut follow = vec![];
    let mut back: Vec<(String, String)> = vec![];
    let (mut similar, mut ordered) = (0usize, 0usize);
    let mut entries: Vec<Entry> = vec![];
    for (k, (p, pair)) in parsed.iter().zip(&pairs).enumerate() {
        let mut e = match pair.map(|(i, _)| &cands[i]) {
            Some(c) => Entry {
                id: if c.id.is_empty() {
                    next += 1;
                    format!("e{next}")
                } else {
                    c.id.clone()
                },
                layer: c.layer.clone(),
                n: c.n.or_else(|| c.layer.as_deref().and_then(fragment_n).filter(|n| item_ns.contains(n))),
                edited: c.edited,
                styled: c.styled,
                ..Default::default()
            },
            None => {
                next += 1;
                Entry { id: format!("e{next}"), ..Default::default() }
            }
        };
        e.tag = p.tag.clone();
        e.text = p.text.clone();
        e.item = match ask.pins {
            Some(pins) => pins.get(k).copied().flatten(),
            None => pair.and_then(|(i, _)| cands[i].item),
        };
        let placed_here = ask.placed.and_then(|m| m.get(&e.id));
        if let Some(l) = placed_here {
            e.layer = l.as_str().map(str::to_string);
            // (a text named after an item, pasted in its balloon, takes that item: no other entry is given it)
            e.n = e.layer.as_deref().and_then(fragment_n).filter(|n| item_ns.contains(n));
            e.edited = false;
        }
        // ---- its layer follows the words, cased by its tag, until someone edits the layer's own
        if let (Some((i, step)), None, false) = (*pair, placed_here, e.edited) {
            let c = &cands[i];
            if let Some(layer) = &c.layer {
                let words = cased(&e.tag, &e.text);
                let changed = if c.tag.is_empty() { match_key(&c.words) != match_key(&words) } else { cased(&c.tag, &c.words) != words };
                if changed {
                    back.push((layer.clone(), words_on_page(layer, if c.tag.is_empty() { c.words.clone() } else { cased(&c.tag, &c.words) })));
                    say(layer, &words, &mut follow, &mut also);
                    match step {
                        Step::Similar => similar += 1,
                        Step::Order => ordered += 1,
                        _ => {}
                    }
                }
                // (the tag changed: the text takes its look)
                if !ask.keep_look && !c.tag.is_empty() && norm_tag(&c.tag) != norm_tag(&e.tag) {
                    if let Some(t) = tag_of(&e.tag) {
                        follow.push(json!({"layer": layer, "kind": "style", "data": tag_follow(tag_of(&c.tag), t, font_family)}));
                    }
                }
            }
        }
        entries.push(e);
    }
    // ---- the texts that stayed without an entry, where they were among the entries
    let mut anchored: Vec<(i64, u8, usize, Option<usize>)> = (0..entries.len()).map(|j| (j as i64, 0, 0, Some(j))).collect();
    let pair_of: std::collections::HashMap<usize, usize> = pairs.iter().enumerate().filter_map(|(j, p)| p.map(|(i, _)| (i, j))).collect();
    let mut last = -1i64;
    let mut waiting: Vec<(i64, usize)> = vec![];
    for (i, c) in cands.iter().enumerate() {
        if let Some(j) = pair_of.get(&i) {
            last = *j as i64;
        } else if c.layer.is_some() {
            waiting.push((last, i));
        }
    }
    for (a, i) in &waiting {
        anchored.push((*a, 1, *i, None));
    }
    anchored.sort();
    let mut seq: Vec<Row> = anchored
        .into_iter()
        .map(|(_, _, i, j)| match j {
            Some(j) => Row::Entry(j),
            None => {
                let c = &cands[i];
                Row::Text(Gone { layer: c.layer.clone().unwrap_or_default(), id: c.id.clone(), tag: c.tag.clone(), text: c.words.clone(), n: c.n, edited: c.edited, at: 0, apart: c.apart })
            }
        })
        .collect();
    // ---- a paste's layer is no one else's
    let taken: Vec<String> = entries.iter().filter_map(|e| e.layer.clone()).collect();
    seq.retain(|r| !matches!(r, Row::Text(g) if taken.contains(&g.layer)));
    // ---- links by hand: the guion's words win
    let mut linked_words = 0usize;
    for l in ask.link {
        let Some(e) = entries.get(l.entry).cloned() else { continue };
        let was = e.layer.clone();
        let release = |seq: &mut Vec<Row>, at: usize, g: Gone| {
            let pos = seq.iter().position(|r| matches!(r, Row::Entry(j) if *j == at)).map_or(seq.len(), |p| p + 1);
            seq.insert(pos, Row::Text(g));
        };
        let as_gone = |e: &Entry, layer: String| Gone { layer, id: String::new(), tag: e.tag.clone(), text: e.text.clone(), n: e.n, edited: e.edited, at: 0, apart: true };
        match &l.layer {
            Some(layer) => {
                // (the text's other entry is left unplaced; the entry's other text, without an entry)
                for x in entries.iter_mut().filter(|x| x.layer.as_deref() == Some(layer.as_str())) {
                    x.layer = None;
                    x.n = None;
                    x.edited = false;
                }
                seq.retain(|r| !matches!(r, Row::Text(g) if g.layer == *layer));
                if let Some(w) = was.filter(|w| w != layer) {
                    let g = as_gone(&e, w);
                    release(&mut seq, l.entry, g);
                }
                let x = &mut entries[l.entry];
                x.layer = Some(layer.clone());
                x.n = fragment_n(layer).filter(|n| item_ns.contains(n));
                // (its pin is its text's item from now: none for a text out of every item)
                x.item = x.n;
                x.edited = false;
                let words = cased(&x.tag, &x.text);
                let on_page = name_of(layer).and_then(|n| texts.by_name.get(&n).map(|t| t.words.clone()));
                if on_page.as_deref().is_none_or(|w| match_key(w) != match_key(&words)) {
                    back.push((layer.clone(), on_page.unwrap_or_default()));
                    say(layer, &words, &mut follow, &mut also);
                    linked_words += 1;
                }
            }
            None => {
                if let Some(w) = was {
                    let g = as_gone(&e, w);
                    release(&mut seq, l.entry, g);
                }
                let x = &mut entries[l.entry];
                x.layer = None;
                x.n = None;
                x.item = None;
                x.edited = false;
            }
        }
    }
    let gone: Vec<Gone> = seq
        .into_iter()
        .enumerate()
        .filter_map(|(at, r)| match r {
            Row::Text(g) => Some(Gone { at, ..g }),
            Row::Entry(_) => None,
        })
        .collect();
    // ---- the way back: what the guion was before everything was cut, or before this write
    let snap_before = || match (&old.cut, old.entries.is_empty()) {
        (Some(c), true) => (**c).clone(),
        _ => Snap { text: old.text.clone(), entries: old.entries.clone(), gone: old.gone.clone() },
    };
    let version = old.version + 1;
    let guesses = similar + ordered;
    let by_links = ask.link.iter().any(|l| l.layer.is_some());
    let wants_undo = guesses >= 2 || by_links || ask.way_back;
    let undo = wants_undo.then(|| Box::new(Undo { version, snap: snap_before(), back: back.clone(), also: also.clone() }));
    let step = match (by_links, similar > 0, ordered > 0) {
        _ if ask.way_back && !by_links => "replace",
        (true, ..) => "link",
        (_, true, true) => "similar+order",
        (_, true, false) => "similar",
        _ => "order",
    };
    // (one text taken back by order or by words is said to no one, but the telemetry's line counts it if it was out)
    let out_of_guion = pairs.iter().flatten().filter(|(i, s)| matches!(s, Step::Similar | Step::Order) && !cands[*i].live && cands[*i].layer.is_some()).count();
    let guessed = (wants_undo || out_of_guion > 0).then(|| Guessed { texts: guesses + linked_words, step: step.to_string(), undo: wants_undo.then_some(version) });
    let cut = if entries.is_empty() {
        // (the first empty write keeps what was there; more of them don't lose it)
        if old.entries.is_empty() { old.cut.clone() } else { Some(Box::new(Snap { text: old.text.clone(), entries: old.entries.clone(), gone: old.gone.clone() })) }
    } else {
        None
    };
    let stored = Stored { text: ask.text.to_string(), version, by: by.to_string(), at, next, entries, gone, cut, undo };
    Wrote { stored, notice, follow, guessed }
}

/// What became of an edit_text's new words in the item's guion entry.
#[derive(Debug, PartialEq)]
pub enum Words {
    /// Written: the entry says them.
    Wrote,
    /// It says them already (its case by its tag, its line breaks apart).
    Same,
    /// The item has no entry, or these words can't be written as one.
    NoEntry,
    /// The guion is a person's, last written by them: their words stay.
    Theirs { by: String, says: String },
}

/// Whether a guion's last writer is a person: the tools write as `agente:<name>`, the automatic translation as `ai`.
fn by_person(by: &str) -> bool {
    !by.is_empty() && by != "ai" && !by.starts_with("agente:")
}

/// The guion's text with its `k`-th entry saying `words`, its tag as written and the comments among its lines kept; its lines as `words` breaks them. None when
/// the result wouldn't read back as that entry with those words (the guion is plain text: a first line that reads as a tag, say).
pub(crate) fn entry_with_words(text: &str, k: usize, words: &str, tag_names: &[String]) -> Option<String> {
    let parsed: Vec<Parsed> = parse(text, tag_names).into_iter().filter(|p| !p.note).collect();
    let at = parsed.get(k)?;
    let new: Vec<String> = words.lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| if l.starts_with('#') || l.starts_with("//") { format!("\\{l}") } else { l.to_string() }).collect();
    let (first, more) = new.split_first()?;
    let lines: Vec<String> = text.replace("\r\n", "\n").replace('\r', "\n").split('\n').map(str::to_string).collect();
    let line = lines.get(at.line)?.trim().to_string();
    let said_tag = tag_of(&line).filter(|(name, _)| tag_names.iter().any(|t| norm_tag(t) == norm_tag(name)) || new_tag(name)).map(|(name, _)| name);
    let write = |tag: Option<&str>| {
        let mut out = lines.clone();
        out[at.line] = tag.map_or_else(|| first.clone(), |t| format!("{t}: {first}"));
        // (its lines after the first go, a comment among them stays)
        let mut i = at.line + 1;
        while i < out.len() && !out[i].trim().is_empty() && page_mark(out[i].trim()).is_none() {
            if comment(out[i].trim()).is_some() {
                i += 1;
            } else {
                out.remove(i);
            }
        }
        for (j, l) in more.iter().enumerate() {
            out.insert(at.line + 1 + j, l.clone());
        }
        out.join("\n")
    };
    let reads_back = |t: &str| {
        let p: Vec<Parsed> = parse(t, tag_names).into_iter().filter(|p| !p.note).collect();
        let want = new.iter().map(|l| unescaped(l)).collect::<Vec<_>>().join("\n");
        p.len() == parsed.len() && p[k].text == want && norm_tag(&p[k].tag) == norm_tag(&at.tag)
    };
    // (an entry that said no tag says it only when its new words would read as one)
    let plain = write(said_tag.as_deref());
    if reads_back(&plain) {
        return Some(plain);
    }
    let tagged = write(Some(at.tag.as_str()));
    reads_back(&tagged).then_some(tagged)
}

/// An edit_text's new words on item `n`'s text, in its entry: no reconciling and nothing for the text to follow, it says them already.
pub(crate) fn with_words(old: &Stored, entry: usize, words: &str, tags: &[Tag], by: &str, at: u64) -> Result<Stored, Words> {
    let names: Vec<String> = tags.iter().map(|t| t.name.clone()).collect();
    let e = old.entries.get(entry).ok_or(Words::NoEntry)?;
    let cased = |w: &str| tags.iter().find(|t| norm_tag(&t.name) == norm_tag(&e.tag)).map_or_else(|| w.to_string(), |t| t.cased(w));
    if same_letters(&cased(&e.text), &cased(words)) {
        return Err(Words::Same);
    }
    if by_person(&old.by) {
        return Err(Words::Theirs { by: old.by.clone(), says: e.text.clone() });
    }
    let text = entry_with_words(&old.text, entry, words, &names).ok_or(Words::NoEntry)?;
    let mut s = old.clone();
    let now = parse(&text, &names).into_iter().filter(|p| !p.note).nth(entry).ok_or(Words::NoEntry)?;
    s.entries[entry].text = now.text;
    s.entries[entry].edited = false;
    s.text = text;
    s.version += 1;
    s.by = by.to_string();
    s.at = at;
    s.undo = None;
    Ok(s)
}

/// Item `n`'s entry in the guion says `words`, what edit_text just gave its text. -> what became of them.
pub fn words_from_text(page: &Page, lang: &str, n: u64, words: &str, by: &str, live: &crate::liveops::LiveOps) -> anyhow::Result<Words> {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let old = load(page, lang);
    let now = links(&old, &items(page), &texts_now(page, lang, live), lang);
    let Some(k) = now.iter().position(|(m, _)| *m == Some(n)) else { return Ok(Words::NoEntry) };
    match with_words(&old, k, words, &tags(&page.dir), by, now_ms()) {
        Ok(s) => {
            store(page, lang, &s)?;
            crate::translator::seen(page, lang, &s, by, &[]);
            Ok(Words::Wrote)
        }
        Err(w) => Ok(w),
    }
}

/// A place in the guion's order while a write is worked out.
enum Row {
    Entry(usize),
    Text(Gone),
}

/// The page's guion in `lang` replaced by `ask.text` (last writer wins: a `base_version` behind another author's
/// version is told as `overwritten`), reconciled against the store as it is now.
/// What `write` would make of `ask`, nothing written: the answer of a `dry` PUT.
pub fn dry_write(page: &Page, lang: &str, ask: &Asked, by: &str, live: &crate::liveops::LiveOps, font_family: &dyn Fn(&str) -> Option<String>) -> Wrote {
    work_out(&load(page, lang), lang, ask, &tags(&page.dir), &items(page), &texts_now(page, lang, live), by, now_ms(), font_family)
}

pub fn write(page: &Page, lang: &str, ask: &Asked, by: &str, live: &crate::liveops::LiveOps, font_family: &dyn Fn(&str) -> Option<String>) -> anyhow::Result<Wrote> {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let tags = tags(&page.dir);
    let old = load(page, lang);
    let key = format!("{}|{lang}", page.key());
    remember(&key, old.version, &old.text);
    // (two people typing at once: this one left from a version before the one now, another author's. What each
    // changed is kept, by entries; an agent's whole replace is its own business)
    let both = ask.base.filter(|b| *b != old.version && !old.by.is_empty() && old.by != by && !ask.way_back).and_then(|b| remembered(&key, b)).map(|base| crate::guionmerge::merge3(&base, ask.text, &old.text));
    let (its, texts) = (items(page), texts_now(page, lang, live));
    let w = match &both {
        // (the other's changes come in: each entry keeps the pin it had; nothing of theirs went, so nobody is told)
        Some(m) if m.text != ask.text => {
            let with = Asked { text: &m.text, pins: None, base: if m.clean { Some(old.version) } else { ask.base }, placed: ask.placed, link: ask.link, keep_look: ask.keep_look, way_back: ask.way_back };
            work_out(&old, lang, &with, &tags, &its, &texts, by, now_ms(), font_family)
        }
        Some(m) if m.clean => {
            let with = Asked { text: ask.text, pins: ask.pins, base: Some(old.version), placed: ask.placed, link: ask.link, keep_look: ask.keep_look, way_back: ask.way_back };
            work_out(&old, lang, &with, &tags, &its, &texts, by, now_ms(), font_family)
        }
        _ => work_out(&old, lang, ask, &tags, &its, &texts, by, now_ms(), font_family),
    };
    store(page, lang, &w.stored)?;
    remember(&key, w.stored.version, &w.stored.text);
    crate::translator::seen(page, lang, &w.stored, by, &[]);
    Ok(w)
}

/// How many of a guion's last versions are kept to merge against, and of how many guions.
const BASES_EACH: usize = 40;
const BASES_GUIONS: usize = 400;

type Bases = (std::collections::VecDeque<String>, std::collections::HashMap<String, std::collections::VecDeque<(u64, String)>>);

/// The text each guion had at its last versions, in memory: what a write that left from one of them is merged against.
/// After a restart there are none, and the last writer wins as before, told as `overwritten`.
fn bases() -> &'static std::sync::Mutex<Bases> {
    static B: std::sync::OnceLock<std::sync::Mutex<Bases>> = std::sync::OnceLock::new();
    B.get_or_init(Default::default)
}

fn remember(key: &str, version: u64, text: &str) {
    let mut b = bases().lock().unwrap_or_else(|e| e.into_inner());
    if !b.1.contains_key(key) {
        b.0.push_back(key.to_string());
        if b.0.len() > BASES_GUIONS {
            if let Some(gone) = b.0.pop_front() {
                b.1.remove(&gone);
            }
        }
    }
    let l = b.1.entry(key.to_string()).or_default();
    if !l.iter().any(|(v, _)| *v == version) {
        l.push_back((version, text.to_string()));
        if l.len() > BASES_EACH {
            l.pop_front();
        }
    }
}

fn remembered(key: &str, version: u64) -> Option<String> {
    bases().lock().unwrap_or_else(|e| e.into_inner()).1.get(key)?.iter().find(|(v, _)| *v == version).map(|(_, t)| t.clone())
}


/// The entries of `old` (their places) a write leaves out: their ids are not in `new`.
pub fn left_out(old: &Stored, new: &Stored) -> Vec<usize> {
    let ids: std::collections::HashSet<&str> = new.entries.iter().map(|e| e.id.as_str()).collect();
    old.entries.iter().enumerate().filter(|(_, e)| !ids.contains(e.id.as_str())).map(|(k, _)| k).collect()
}

/// The guion as it was before an agent replaced it whole, kept beside the page's PSD versions
/// (`history/<ch>/<page>/script.<lang>@<ms>@<by>.json`, restored as a write of its text and pins). -> its id.
pub fn keep_version(page: &Page, lang: &str, old: &Stored, by: &str) -> anyhow::Result<String> {
    let dir = page.dir.join(".capikoma").join("history").join(&page.chapter).join(&page.page);
    std::fs::create_dir_all(&dir)?;
    let id = format!("script.{lang}@{}@{}.json", now_ms(), crate::store::quote(by));
    write_atomic(&dir.join(&id), &serde_json::to_vec(old)?)?;
    Ok(id)
}

/// One change to a guion's entries, by number as `GET script` lists them (1 the first): what an agent sends instead of
/// the whole text, so no entry it didn't name can go. `entry` finds the entry; without it, `item` finds the one pinned
/// there. Set: its words and tag (each kept when not said), `item` its pin when `entry` found it. Add: after entry
/// `after` (0: first; not said: before the first entry pinned past `item`, else last). Remove: that one entry.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum EntryOp {
    Set {
        #[serde(default)]
        entry: Option<usize>,
        #[serde(default)]
        item: Option<u64>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        tag: Option<String>,
    },
    Add {
        text: String,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        item: Option<u64>,
        #[serde(default)]
        after: Option<usize>,
    },
    Remove {
        #[serde(default)]
        entry: Option<usize>,
        #[serde(default)]
        item: Option<u64>,
    },
}

/// What entry ops make of a guion: its new text, each entry's pin in order, the ids of the entries removed.
#[derive(Debug, PartialEq)]
pub struct OpsMade {
    pub text: String,
    pub pins: Vec<Option<u64>>,
    pub removed: Vec<String>,
}

/// An entry's lines as the guion writes them: `TAG: first` and the rest, `#` and `//` at a line's start escaped.
fn entry_block(tag: &str, words: &str) -> Result<Vec<String>, String> {
    let lines: Vec<String> = words.lines().map(str::trim).filter(|l| !l.is_empty() && page_mark(l).is_none()).map(|l| if l.starts_with('#') || l.starts_with("//") { format!("\\{l}") } else { l.to_string() }).collect();
    let (first, more) = lines.split_first().ok_or("an entry says its words: `text`")?;
    Ok(std::iter::once(format!("{tag}: {first}")).chain(more.iter().cloned()).collect())
}

/// An op's words and tag taken apart: a known tag the words start with ("TEXTO: ¡TE LO DIJE!", an agent writing the
/// guion's line into `text`) is the entry's tag, never its words; one that differs from the op's `tag` is refused.
fn split_words<'a>(words: &'a str, tag: &Option<String>, tag_names: &[String], i: usize) -> Result<(&'a str, Option<String>), String> {
    let mut rest = words.trim_start();
    let mut said: Option<String> = None;
    while let Some((name, _)) = tag_of(rest.lines().next().unwrap_or("")) {
        let Some(t) = tag_names.iter().find(|t| norm_tag(t) == norm_tag(&name)) else { break };
        if said.as_deref().is_some_and(|s| norm_tag(s) != norm_tag(t)) {
            return Err(format!("op {}: the words start with two tags ({} and {t}): `text` holds only the words, `tag` the tag", i + 1, said.unwrap_or_default()));
        }
        said = Some(t.clone());
        rest = rest.split_once(':').map_or("", |(_, r)| r).trim_start();
    }
    match (tag.as_deref().map(str::trim).filter(|t| !t.is_empty()), said) {
        (Some(want), Some(s)) if norm_tag(want) != norm_tag(&s) => Err(format!("op {}: the words start with the tag {s} but `tag` says {want}: `text` holds only the words, `tag` the tag", i + 1)),
        (Some(want), _) => Ok((rest, Some(want.to_string()))),
        (None, s) => Ok((rest, s)),
    }
}

/// Lines [from, to) the `k`-th entry (notes aside) takes in the text's lines.
fn entry_span(lines: &[String], parsed: &[Parsed], k: usize) -> Option<(usize, usize)> {
    let from = parsed.get(k)?.line;
    let mut to = from + 1;
    while to < lines.len() && !lines[to].trim().is_empty() && page_mark(lines[to].trim()).is_none() {
        to += 1;
    }
    Some((from, to))
}

/// `ops` on the guion `s`, in order, as text: nothing else moves, comments and other entries kept as they were.
pub fn with_ops(s: &Stored, ops: &[EntryOp], tag_names: &[String]) -> Result<OpsMade, String> {
    let entries = |t: &str| -> Vec<Parsed> { parse(t, tag_names).into_iter().filter(|p| !p.note).collect() };
    let mut text = s.text.replace("\r\n", "\n").replace('\r', "\n");
    let now = entries(&text);
    let same = now.len() == s.entries.len();
    let mut pins: Vec<Option<u64>> = (0..now.len()).map(|k| if same { s.entries[k].item } else { None }).collect();
    let mut ids: Vec<Option<String>> = (0..now.len()).map(|k| same.then(|| s.entries[k].id.clone())).collect();
    let mut removed = vec![];
    for (i, op) in ops.iter().enumerate() {
        let parsed = entries(&text);
        let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
        let n = parsed.len();
        let find = |entry: Option<usize>, item: Option<u64>| -> Result<usize, String> {
            match (entry, item) {
                (Some(e), _) if (1..=n).contains(&e) => Ok(e - 1),
                (Some(e), _) => Err(format!("op {}: the guion has {n} entries, no entry {e}", i + 1)),
                (None, Some(it)) => pins.iter().position(|p| *p == Some(it)).ok_or_else(|| format!("op {}: no entry is pinned to item {it}: say its `entry` number", i + 1)),
                (None, None) => Err(format!("op {}: say the `entry` number (1 the first) or its `item`", i + 1)),
            }
        };
        let tag_or = |t: &Option<String>, was: &str| t.as_deref().map(str::trim).filter(|t| !t.is_empty()).unwrap_or(was).to_uppercase();
        let want: usize;
        match op {
            EntryOp::Set { entry, item, text: words, tag } => {
                let k = find(*entry, if entry.is_some() { None } else { *item })?;
                let p = &parsed[k];
                let (from, to) = entry_span(&lines, &parsed, k).ok_or("no such entry")?;
                let notes: Vec<String> = lines[from + 1..to].iter().filter(|l| comment(l.trim()).is_some()).cloned().collect();
                let (words, tag) = match words { Some(w) => split_words(w, tag, tag_names, i)?, None => (p.text.as_str(), tag.clone()) };
                let block = entry_block(&tag_or(&tag, &p.tag), words)?;
                lines.splice(from..to, block.into_iter().chain(notes));
                if entry.is_some() && item.is_some() {
                    pins[k] = *item;
                }
                want = n;
            }
            EntryOp::Add { text: words, tag, item, after } => {
                let at = match (after, item) {
                    (Some(a), _) if *a <= n => *a,
                    (Some(a), _) => return Err(format!("op {}: `after` {a}: the guion has {n} entries", i + 1)),
                    (None, Some(it)) => pins.iter().position(|p| p.is_some_and(|p| p > *it)).unwrap_or(n),
                    (None, None) => n,
                };
                let (words, tag) = split_words(words, tag, tag_names, i)?;
                let block = entry_block(&tag_or(&tag, "TEXTO"), words)?;
                if n == 0 {
                    while lines.last().is_some_and(|l| l.trim().is_empty()) {
                        lines.pop();
                    }
                    if !lines.is_empty() {
                        lines.push(String::new());
                    }
                    lines.extend(block);
                } else if at == 0 {
                    let from = parsed[0].line;
                    lines.splice(from..from, block.into_iter().chain(std::iter::once(String::new())));
                } else {
                    let (_, to) = entry_span(&lines, &parsed, at - 1).ok_or("no such entry")?;
                    lines.splice(to..to, std::iter::once(String::new()).chain(block));
                }
                pins.insert(at, *item);
                ids.insert(at, None);
                want = n + 1;
            }
            EntryOp::Remove { entry, item } => {
                let k = find(*entry, if entry.is_some() { None } else { *item })?;
                let (from, mut to) = entry_span(&lines, &parsed, k).ok_or("no such entry")?;
                // (and one blank line beside it)
                let mut from = from;
                if to < lines.len() && lines[to].trim().is_empty() {
                    to += 1;
                } else if from > 0 && lines[from - 1].trim().is_empty() {
                    from -= 1;
                }
                lines.drain(from..to);
                pins.remove(k);
                if let Some(id) = ids.remove(k) {
                    removed.push(id);
                }
                want = n - 1;
            }
        }
        text = lines.join("\n");
        if entries(&text).len() != want {
            return Err(format!("op {}: its words would read as another number of entries (a blank line or a page mark in them?)", i + 1));
        }
    }
    Ok(OpsMade { text, pins, removed })
}

/// Why a Deshacer can't go.
#[derive(Debug, PartialEq)]
pub enum UndoRefused {
    /// The guion changed after the write it would take back.
    Changed,
}

/// A guion entry's words without its marks: `**bold**`, `*italic*`, `***both***` around words (the pipeline's
/// script.split_marks sets their style). An asterisk with no pair stays.
pub fn strip_marks(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let word = |ch: char| ch.is_alphanumeric() || ch == '_';
    while i < c.len() {
        if c[i] == '*' && (i == 0 || (!word(c[i - 1]) && c[i - 1] != '*')) {
            let mut k = 0;
            while i + k < c.len() && c[i + k] == '*' && k < 3 {
                k += 1;
            }
            let open_ok = i + k < c.len() && !c[i + k].is_whitespace() && c[i + k] != '*';
            if open_ok {
                // (its pair: the same run of k, after a letter that isn't a space, with no letter after it)
                let mut j = i + k;
                let mut found = None;
                while j + k <= c.len() {
                    if c[j..j + k].iter().all(|x| *x == '*') && !c[j - 1].is_whitespace() && c[j - 1] != '*'
                        && (j + k == c.len() || (!word(c[j + k]) && c[j + k] != '*')) {
                        found = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(j) = found {
                    out.extend(&c[i + k..j]);
                    i = j + k;
                    continue;
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

/// The write of version `version` taken back: the guion as it was, and each text's words.
pub(crate) fn undone(old: &Stored, version: u64, by: &str, at: u64) -> Result<Wrote, UndoRefused> {
    let u = old.undo.as_ref().filter(|u| u.version == version && old.version == version).ok_or(UndoRefused::Changed)?;
    let mut follow: Vec<Value> = u.back.iter().filter(|(_, w)| !w.is_empty()).map(|(l, w)| json!({"layer": l, "kind": "text", "data": {"text": w, "guion": true}})).collect();
    follow.extend(u.also.iter().cloned());
    let stored = Stored { text: u.snap.text.clone(), version: old.version + 1, by: by.to_string(), at, next: old.next, entries: u.snap.entries.clone(), gone: u.snap.gone.clone(), cut: None, undo: None };
    Ok(Wrote { stored, notice: None, follow, guessed: None })
}

/// Deshacer of a guess, in the store.
pub fn undo(page: &Page, lang: &str, version: u64, by: &str) -> anyhow::Result<Result<Wrote, UndoRefused>> {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let old = load(page, lang);
    match undone(&old, version, by, now_ms()) {
        Ok(w) => {
            store(page, lang, &w.stored)?;
            Ok(Ok(w))
        }
        Err(e) => Ok(Err(e)),
    }
}

/// A page opened whose texts lost their entries before links were kept (or by anything else): an entry with the same
/// words takes its text back, nothing on the page changes. -> whether the store changed.
pub fn heal(page: &Page, lang: &str, live: &crate::liveops::LiveOps) -> anyhow::Result<bool> {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let old = load(page, lang);
    if old.entries.is_empty() {
        return Ok(false);
    }
    let (tags, its, texts) = (tags(&page.dir), items(page), texts_now(page, lang, live));
    if !texts.known {
        return Ok(false);
    }
    let w = work_out(&old, lang, &Asked { text: &old.text, ..Asked::default() }, &tags, &its, &texts, &old.by, old.at, &|_| None);
    let linked = |s: &Stored| links(s, &its, &texts, lang).into_iter().map(|x| x.1).collect::<Vec<_>>();
    if !w.follow.is_empty() || linked(&w.stored) == linked(&old) {
        return Ok(false);
    }
    // (the same version: nobody wrote anything; a way back stays as it was)
    store(page, lang, &Stored { version: old.version, undo: old.undo.clone(), cut: old.cut.clone(), ..w.stored })?;
    Ok(true)
}

/// The notice of a write that did not start from the version now, another author's (one author's own writes in a
/// row, from two tabs of theirs, are not told).
fn stale(old: &Stored, base: Option<u64>, by: &str, lang: &str) -> Option<Value> {
    base.filter(|b| *b != old.version && !old.by.is_empty() && old.by != by).map(|_| json!({"kind": "overwritten", "layer": format!("script/{lang}"), "by": old.by, "version": old.version}))
}

/// Ops someone posted on the page's texts, as the links see them: a `text` of their own in a layer that follows an
/// entry makes it `edited` (it stops following), the entry's own words again ends that; a layer renamed takes its link
/// along. A lettered text's new words on an entry the chapter translator wrote are a correction of it (translator.rs).
/// -> the languages whose guion changed.
pub fn ops_seen(page: &Page, ops: &[Value], by: &str, live: &crate::liveops::LiveOps) -> Vec<String> {
    let mut by_lang: std::collections::BTreeMap<String, Vec<&Value>> = Default::default();
    for o in ops {
        let layer = o["layer"].as_str().unwrap_or("");
        let renamed = o["kind"] == "props" && o["data"]["name"].is_string();
        let by_hand = o["kind"] == "style" && o["hand"] == true;
        if (o["kind"] == "text" && o["data"]["guion"] != true) || renamed || by_hand {
            if let Some(lang) = layer.split_once('/').and_then(|(g, _)| g.strip_prefix("lang_")) {
                by_lang.entry(lang.to_string()).or_default().push(o);
            }
        }
    }
    if by_lang.is_empty() {
        return vec![];
    }
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = vec![];
    let names = tags(&page.dir);
    for (lang, hit) in by_lang {
        let mut s = load(page, &lang);
        if s.entries.is_empty() && s.gone.is_empty() {
            continue;
        }
        let (its, texts) = (items(page), texts_now(page, &lang, live));
        let now = links(&s, &its, &texts, &lang);
        let words: Vec<(String, String)> = hit
            .iter()
            .filter(|o| o["kind"] == "text")
            .filter_map(|o| Some((o["layer"].as_str()?, o["data"]["text"].as_str()?)))
            .flat_map(|(layer, w)| s.entries.iter().zip(&now).filter(move |(_, (_, l))| l.as_deref() == Some(layer)).map(move |(e, _)| (e.id.clone(), w.to_string())))
            .collect();
        if apply_seen(&mut s, &hit, &names, &its, &texts, &lang) && store(page, &lang, &s).is_ok() {
            if !words.is_empty() {
                crate::translator::seen(page, &lang, &s, by, &words);
            }
            out.push(lang);
        }
    }
    out
}

fn apply_seen(s: &mut Stored, ops: &[&Value], tags: &[Tag], its: &[Item], texts: &Texts, lang: &str) -> bool {
    let cased = |tag: &str, words: &str| tags.iter().find(|t| norm_tag(&t.name) == norm_tag(tag)).map_or_else(|| words.to_string(), |t| t.cased(words));
    let mut any = false;
    for o in ops {
        let layer = o["layer"].as_str().unwrap_or("");
        if o["kind"] == "props" {
            let to = format!("lang_{lang}/{}", o["data"]["name"].as_str().unwrap_or(""));
            for l in s.entries.iter_mut().filter_map(|e| e.layer.as_mut()).filter(|l| *l == layer) {
                *l = to.clone();
                any = true;
            }
            for g in s.gone.iter_mut().filter(|g| g.layer == layer) {
                g.layer = to.clone();
                any = true;
            }
            continue;
        }
        if o["kind"] == "style" {
            let now = links(s, its, texts, lang);
            for (e, (_, l)) in s.entries.iter_mut().zip(now) {
                if l.as_deref() == Some(layer) && !e.styled {
                    e.styled = true;
                    any = true;
                }
            }
            continue;
        }
        let words = o["data"]["text"].as_str();
        let differs = |tag: &str, text: &str| words.is_none_or(|w| !same_letters(w, &cased(tag, text)));
        let now = links(s, its, texts, lang);
        for (e, (_, l)) in s.entries.iter_mut().zip(now) {
            if l.as_deref() == Some(layer) {
                let edited = differs(&e.tag, &e.text);
                any |= e.edited != edited;
                e.edited = edited;
            }
        }
        for g in s.gone.iter_mut().filter(|g| g.layer == layer) {
            if g.tag.is_empty() {
                if let Some(w) = words {
                    any |= g.text != w;
                    g.text = w.to_string();
                }
            } else {
                let edited = differs(&g.tag, &g.text);
                any |= g.edited != edited;
                g.edited = edited;
            }
        }
    }
    any
}

/// Where an entry goes when placed at (x, y) (PSD px): the smallest detected item whose box holds the point (its
/// balloon or block, raw px times the PSD's scale), else none (point text there).
pub fn item_at(page: &Page, x: f64, y: f64) -> Option<(Item, f64)> {
    let s = scale(page);
    let (rx, ry) = (x / s, y / s);
    items(page)
        .into_iter()
        .filter(|it| it.bx[0] <= rx && rx <= it.bx[2] && it.bx[1] <= ry && ry <= it.bx[3])
        .min_by(|a, b| area(&a.bx).total_cmp(&area(&b.bx)))
        .map(|it| (it, s))
}

/// PSD px per raw px.
fn scale(page: &Page) -> f64 {
    match (page.psd_size(), page.raw_size()) {
        (Some((pw, _)), Some((rw, _))) if rw > 0 => pw as f64 / rw as f64,
        _ => 1.0,
    }
}

fn area(b: &[f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

/// The ops that place an entry: a text layer in `lang_<x>` (the item's `fragment_<n>_K` in a balloon or block,
/// the page's next unused `fragment_<n>_1` as point text elsewhere) with its words cased and styled by its tag (never the tag's own text).
/// `font_family`: the family of a font file under the fonts folder. -> (ops, layer, n).
pub fn place_ops(page: &Page, lang: &str, e: &Entry, tag: &Tag, x: f64, y: f64, live: &crate::liveops::LiveOps, font_family: impl Fn(&str) -> Option<String>) -> (Vec<Value>, String, Option<u64>) {
    let names = texts_now(page, lang, live).by_name;
    let free = |base: String| -> String {
        if !names.contains_key(&base) {
            return base;
        }
        (2..).map(|k| format!("{base}_{k}")).find(|n| !names.contains_key(n)).unwrap()
    };
    let hit = item_at(page, x, y);
    let mut data = json!({"type": "text", "text": tag.cased(&e.text), "color": tag.color, "align": tag.align});
    let (name, n) = match &hit {
        Some((it, s)) => {
            // (the text inside the balloon: its box less a margin, like Capishot's type in bubble)
            let b = it.bx.map(|v| v * s);
            let (w, h) = (b[2] - b[0], b[3] - b[1]);
            let inset = if it.kind == "balloon" { 0.14 } else { 0.0 };
            data["box"] = json!([(b[0] + w * inset).round(), (b[1] + h * inset).round(), (w * (1.0 - 2.0 * inset)).round(), (h * (1.0 - 2.0 * inset)).round()]);
            if tag.size == auto() {
                if let Some(lh) = it.lh {
                    data["size"] = json!((lh * s / CAP_RATIO).round());
                }
            }
            let base = (1..).map(|k| format!("fragment_{}_{k}", it.n)).find(|n| !names.contains_key(n)).unwrap();
            (base, Some(it.n))
        }
        None => {
            data["x"] = json!(x.round());
            data["y"] = json!(y.round());
            (free(format!("fragment_{}_1", next_fragment(page))), None)
        }
    };
    if let Some(pt) = tag.size.as_f64() {
        data["size"] = json!(pt);
    }
    if let Some(f) = (!tag.font.is_empty()).then(|| font_family(&tag.font)).flatten() {
        data["font"] = json!(f);
    }
    let layer = format!("lang_{lang}/{name}");
    let mut ops = vec![json!({"layer": layer, "kind": "create", "data": data})];
    let mut st = serde_json::Map::new();
    if tag.bold {
        st.insert("fauxBold".into(), json!(true));
    }
    if tag.italic {
        st.insert("fauxItalic".into(), json!(true));
    }
    // (in its balloon's box a long word breaks with a hyphen of its language; point text never does)
    if hit.is_some() {
        st.insert("hyphenate".into(), json!(true));
        st.insert("language".into(), json!(lang));
    }
    if !st.is_empty() {
        ops.push(json!({"layer": layer, "kind": "style", "data": st}));
    }
    (ops, layer, n)
}

/// An entry placed: its layer and item (none as point text) kept, following its words from now.
pub fn set_placed(page: &Page, lang: &str, id: &str, layer: &str, n: Option<u64>) -> anyhow::Result<()> {
    let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut s = load(page, lang);
    if let Some(e) = s.entries.iter_mut().find(|e| e.id == id) {
        e.layer = Some(layer.to_string());
        e.edited = false;
        e.n = n;
    }
    store(page, lang, &s)
}

/// A font file's family name (its `name` table: the typographic family, else the family), for Capishot's `font`.
pub fn font_family(file: &Path) -> Option<String> {
    font_names(file).map(|(family, _)| family)
}

/// A font file's family and face (its `name` table: the typographic family and subfamily, else the family and subfamily),
/// as Capishot's `font` and `fontStyle` take them; a face it doesn't say is Regular.
pub fn font_names(file: &Path) -> Option<(String, String)> {
    let b = std::fs::read(file).ok()?;
    let u16_at = |o: usize| -> Option<u16> { Some(u16::from_be_bytes([*b.get(o)?, *b.get(o + 1)?])) };
    let u32_at = |o: usize| -> Option<u32> { Some(u32::from_be_bytes([*b.get(o)?, *b.get(o + 1)?, *b.get(o + 2)?, *b.get(o + 3)?])) };
    let tables = u16_at(4)? as usize;
    let name = (0..tables).map(|i| 12 + 16 * i).find(|&o| b.get(o..o + 4) == Some(b"name"))?;
    let base = u32_at(name + 8)? as usize;
    let (count, strings) = (u16_at(base + 2)? as usize, base + u16_at(base + 4)? as usize);
    let (mut family, mut face) = (None::<(u16, String)>, None::<(u16, String)>);
    for i in 0..count {
        let r = base + 6 + 12 * i;
        let (plat, id, len, off) = (u16_at(r)?, u16_at(r + 6)?, u16_at(r + 8)? as usize, u16_at(r + 10)? as usize);
        let best = match id {
            1 | 16 => &mut family,
            2 | 17 => &mut face,
            _ => continue,
        };
        let Some(raw) = b.get(strings + off..strings + off + len) else { continue };
        let s = if plat == 3 || plat == 0 {
            String::from_utf16_lossy(&raw.chunks(2).filter(|c| c.len() == 2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect::<Vec<_>>())
        } else {
            raw.iter().map(|&c| c as char).collect()
        };
        let rank = if id >= 16 { 2 } else { 1 } + if plat == 3 { 10 } else { 0 };
        if best.as_ref().is_none_or(|(r, _)| rank > *r) && !s.trim().is_empty() {
            *best = Some((rank, s.trim().to_string()));
        }
    }
    Some((family?.1, face.map_or_else(|| "Regular".to_string(), |(_, f)| f)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn pins_in_the_text_are_pins() {
        let (t, p) = pins_in_text("3| TEXTO: HOLA\n\n## nota\n\n5|GRITO: ¡NO!\n\nSIN PIN").unwrap();
        assert_eq!(t, "TEXTO: HOLA\n\n## nota\n\nGRITO: ¡NO!\n\nSIN PIN");
        assert_eq!(p, vec![Some(3), Some(5), None]);
        assert!(pins_in_text("TEXTO: HOLA").is_none());
    }

    #[test]
    fn marks_come_off_the_words() {
        assert_eq!(strip_marks("A LA *VERDADERA* NENETO"), "A LA VERDADERA NENETO");
        assert_eq!(strip_marks("**MUY BIEN**, ***YA***."), "MUY BIEN, YA.");
        assert_eq!(strip_marks("5 * 3 y un * suelto"), "5 * 3 y un * suelto");
        assert_eq!(strip_marks("¡*NO*!"), "¡NO!");
    }

    #[test]
    fn edit_text_s_words_in_their_entry() {
        let names: Vec<String> = DEFAULT_TAGS.iter().map(|t| t.0.to_string()).collect();
        let text = "GRITO: ¡MALDICIÓN!\n\n# a note\nSin etiqueta\nsegunda línea\n// dentro\ntercera\n\nNARRACION: otra";
        // (tag as written, nothing else moves)
        assert_eq!(entry_with_words(text, 0, "¡MALDITO!", &names).unwrap(), "GRITO: ¡MALDITO!\n\n# a note\nSin etiqueta\nsegunda línea\n// dentro\ntercera\n\nNARRACION: otra");
        // (its lines as the new words break them; a comment among the old ones stays; no tag written, none added)
        assert_eq!(entry_with_words(text, 1, "Una\n\nDos", &names).unwrap(), "GRITO: ¡MALDICIÓN!\n\n# a note\nUna\nDos\n// dentro\n\nNARRACION: otra");
        assert_eq!(entry_with_words(text, 2, "Nueva", &names).unwrap(), "GRITO: ¡MALDICIÓN!\n\n# a note\nSin etiqueta\nsegunda línea\n// dentro\ntercera\n\nNARRACION: Nueva");
        // (a line that would read as a comment is escaped; first words that would read as a tag take the entry's)
        assert_eq!(entry_with_words("TEXTO: x", 0, "#1 otra vez", &names).unwrap(), "TEXTO: \\#1 otra vez");
        assert_eq!(entry_with_words("Hola", 0, "GRITO: no", &names).unwrap(), "TEXTO: GRITO: no");
        assert!(entry_with_words("Hola", 3, "x", &names).is_none());
        assert!(entry_with_words("Hola", 0, " \n ", &names).is_none());
    }

    #[test]
    fn edit_text_s_words_kept_or_not() {
        let tags = tags(Path::new("/nonexistent"));
        let names: Vec<String> = tags.iter().map(|t| t.name.clone()).collect();
        let text = "GRITO: ¡Maldición!\n\nTEXTO: Una\nDos";
        let parsed = parse(text, &names);
        let entries: Vec<Entry> = parsed.iter().enumerate().map(|(i, p)| Entry { id: format!("e{i}"), tag: p.tag.clone(), text: p.text.clone(), item: Some(i as u64 + 1), edited: i == 0, styled: i == 0, layer: Some(format!("lang_es/fragment_{}_1", i + 1)), ..Default::default() }).collect();
        let old = Stored { text: text.into(), version: 3, by: "agente:a".into(), entries, ..Default::default() };
        let s = with_words(&old, 0, "¡MALDITO!", &tags, "agente:b", 9).unwrap();
        assert_eq!((s.version, s.by.as_str(), s.at, s.entries[0].text.as_str(), s.entries[0].tag.as_str()), (4, "agente:b", 9, "¡MALDITO!", "GRITO"));
        // (it says what its text says again; its look's mark and its link stay; the others untouched)
        assert!(!s.entries[0].edited && s.entries[0].styled && s.entries[0].layer.is_some());
        assert_eq!(s.entries[1], old.entries[1]);
        assert_eq!(s.text, "GRITO: ¡MALDITO!\n\nTEXTO: Una\nDos");
        assert_eq!(s.entries[0].item, Some(1), "its pin stays");
        // (only its lines broken otherwise, a syllable's hyphen, or its case under a tag's: nothing to write)
        assert_eq!(with_words(&old, 1, "Una Dos", &tags, "agente:b", 9).unwrap_err(), Words::Same);
        assert_eq!(with_words(&old, 1, "U-\nna Dos", &tags, "agente:b", 9).unwrap_err(), Words::Same);
        // (a box too narrow broke a word: the guion keeps it whole, «S UPERMAN» never reaches it)
        assert_eq!(with_words(&old, 1, "U\nna\nDos", &tags, "agente:b", 9).unwrap_err(), Words::Same);
        assert!(same_letters("S\nUPERMAN", "SUPERMAN") && same_letters("S UPERMAN", "superman") && !same_letters("SUPERMAN!", "SUPERMAN"));
        // (a person's guion: their words stay)
        let theirs = Stored { by: "lucia".into(), ..old.clone() };
        assert_eq!(with_words(&theirs, 0, "¡MALDITO!", &tags, "agente:b", 9).unwrap_err(), Words::Theirs { by: "lucia".into(), says: "¡Maldición!".into() });
        assert_eq!(with_words(&old, 7, "x", &tags, "agente:b", 9).unwrap_err(), Words::NoEntry);
    }

    fn set(words: &[&str]) -> std::collections::HashSet<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn english_left_is_the_raws_words_in_a_translation() {
        let none = set(&[]);
        assert_eq!(english_left("YOU ERES UN LADRÓN", "YOU THIEF", &none), vec!["you"]);
        assert_eq!(english_left("¡DAMN!", "DAMN!", &none), vec!["damn"]);
        // (a common English word the raw doesn't have there: another's, a typo: not said)
        assert!(english_left("THE END", "SOME WORDS", &none).is_empty());
        // Spanish that shares its letters with the raw's words, the work's names
        assert!(english_left("NO, ME GUSTA LA CARRERA", "NO, ME", &none).is_empty());
        assert!(english_left("LA STEEL BALL RUN", "THE STEEL BALL RUN", &set(&["steel", "ball", "run"])).is_empty());
        // a word broken by the lettering is one word
        assert_eq!(english_left("EVERY- THING", "EVERYTHING", &none), vec!["everything"]);
        assert!(english_left("¡HER-MANO!", "BROTH-ER!", &none).is_empty(), "a word drawn out with a hyphen is one word");
        // a laugh the English way, in any tag
        for (t, l) in [("¡FU\nWA\nHA\nHA\nHA\nHA!!", Some("ha ha ha ha")), ("¡MWAHAHA!", Some("mwahaha")), ("HEHE...", Some("hehe")), ("¡JA, JA!", None), ("¡MUAJAJA!", None), ("HA LLEGADO", None), ("¿HE DICHO ESO? HE...", None), ("CHIHI", None)] {
            assert_eq!(english_laugh(t).as_deref(), l, "{t}");
        }
        // the OCR lost the raw's spaces
        assert_eq!(english_left("TRY THINGS", "LET'STRYAFEWTHINGSTO", &none), vec!["things"]);
    }

    #[test]
    fn marks_say_a_missing_opener_and_one_never_closed() {
        let m = |t: &[&str]| marks_es(&t.iter().enumerate().map(|(k, x)| (k, *x)).collect::<Vec<_>>());
        assert_eq!(m(&["¿ME ESCUCHAS, MALDITO?!"]).iter().map(|x| x.0).collect::<Vec<_>>(), vec![0], "the p2 run's");
        assert!(m(&["UN CUADERNO DE LA MUERTE!"])[0].1.contains('¡'));
        assert!(m(&["¡AAGH, ¿POR QUÉ TÚ...?"])[0].1.contains("never closed"));
        assert!(m(&["WHY?"])[0].1.contains('¿'));
        // a stray opener doesn't pay for a closer pages of balloons later
        let far = m(&["¡AAGH, ¿POR QUÉ?", "¡SÍ!", "¡NO!", "¿OYES, MALDITO?!"]);
        assert_eq!(far.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 3], "{far:?}");
        for fine in [&["¡¿QUÉ?!"][..], &["¿¡QUÉ!?"], &["¡¡YA!!"], &["¿FALTAN", "LOS DATOS?"], &["¡BASTA!", "SIN MARCAS"], &["¡¿!?"], &["¡!"], &["¿?", "¿QUÉ?"], &["¡¿?!"], &[". . ."], &["..."], &["♪"], &["-"]] {
            assert!(m(fine).is_empty(), "{fine:?}");
        }
        // (a balloon of marks alone is text, the Spanish way)
        assert_eq!(m(&["!"]), vec![(0, "marks alone go the Spanish way too: ¡!".to_string())]);
        assert_eq!(m(&["!?"]), vec![(0, "marks alone go the Spanish way too: ¡¿?!".to_string())]);
        assert_eq!(m(&["?", "¿QUÉ?"]).len(), 1);
    }

    #[test]
    fn a_name_one_letter_off_the_works_spelling_is_said() {
        let names = set(&["zeppeli", "machan", "kira", "caballo"]);
        assert_eq!(name_two_ways("GYRO ZEPELI", &names), vec![("zepeli".to_string(), "zeppeli".to_string())]);
        assert_eq!(name_two_ways("YA ESTÁ MACHÁN", &names), Vec::<(String, String)>::new(), "an accent is no other spelling here: one_apart compares plain");
        // short words and other first letters: MIRA is no KIRA, and the name itself is no fault
        assert!(name_two_ways("MIRA A KIRA", &names).is_empty());
        assert!(name_two_ways("HACHAN MACHAN", &names).is_empty());
        // one's plural is the same word
        assert!(name_two_ways("LOS CABALLOS", &names).is_empty());
    }

    #[test]
    fn the_works_names_are_terms_that_read_the_same_and_words_kept_from_a_raw() {
        let d = std::env::temp_dir().join(format!("names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("raw/c1")).unwrap();
        std::fs::write(d.join("rules.yaml"), "obra: {titulo: X}\nglosario:\n  - {original: GYRO ZEPPELI, traduccion: GYRO ZEPPELI}\n  - original: RACE\n    traduccion: {es: CARRERA}\n").unwrap();
        std::fs::create_dir_all(d.join(".capikoma/script/c1")).unwrap();
        std::fs::create_dir_all(d.join(".capikoma/detect/c1")).unwrap();
        let stored = json!({"text": "", "version": 1, "entries": [{"id": "e1", "tag": "TEXTO", "text": "MANDA A LOS DEMÁS, TAZUNA", "layer": null}]});
        std::fs::write(d.join(".capikoma/script/c1/p1.es.json"), stored.to_string()).unwrap();
        std::fs::write(d.join(".capikoma/detect/c1/p1.order.json"), json!({"items": [{"n": 1, "box": [0, 0, 1, 1], "text": "TAZUNASENDSTHEM"}]}).to_string()).unwrap();
        let page = Page { project: "o".into(), chapter: "c1".into(), page: "p2".into(), dir: d.clone() };
        let n = names_known(&page, "es");
        assert!(n.contains("zeppeli") && n.contains("tazuna"), "{n:?}");
        assert!(!n.contains("carrera") && !n.contains("race") && !n.contains("manda"), "{n:?}");
        // the page itself is no other page's spelling
        let own = Page { project: "o".into(), chapter: "c1".into(), page: "p1".into(), dir: d.clone() };
        assert!(!names_known(&own, "es").contains("tazuna"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn checks_name_the_item_and_leave_sound_effects_their_words() {
        let names = set(&[]);
        let rows = vec![(Some(1), "SFX", "THUMP!", Some("THUMP!"), true), (Some(2), "TEXTO", "THE ¡HOLA!", Some("THE HELLO"), true), (Some(3), "RARO", "¿QUÉ?", None, false)];
        let c = checks("es", &rows, &names);
        assert_eq!(c.iter().map(|x| (x["item"].as_u64().unwrap(), x["kind"].as_str().unwrap())).collect::<Vec<_>>(), vec![(2, "english"), (3, "tag")]);
        // another language: only the tag
        assert_eq!(checks("en", &rows, &names).len(), 1);
        // a laugh left the English way is said in a sound's entry too
        let laugh = vec![(Some(1), "SFX", "FU WA HA HA HA HA!!", Some("FU WA HA HA HA HA!!"), true)];
        assert_eq!(checks("es", &laugh, &names)[0]["kind"], "english");
    }

    #[test]
    fn spanish_accents_in_context_are_said_with_the_entry_corrected() {
        // (QP4 yeo p002: «QUIZÁ ALGUIEN SE DE CUENTA…»)
        let (got, fixed) = accents_es("QUIZÁ ALGUIEN SE DE CUENTA…");
        assert_eq!(got, vec![("DE".to_string(), "DÉ".to_string())]);
        assert_eq!(fixed, "QUIZÁ ALGUIEN SE DÉ CUENTA…");
        let (_, fixed) = accents_es("¿QUE HACES? ¡COMO TE ATREVES! TU SABES QUE FUE EL. Creo que si. Quiero mas");
        assert_eq!(fixed, "¿QUÉ HACES? ¡CÓMO TE ATREVES! TÚ SABES QUE FUE ÉL. Creo que sí. Quiero más");
        // (none where the plain word is right)
        for ok in ["EL GATO DE TU CASA.", "SI VIENES, VAMOS.", "LO QUE DE VERDAD...", "Y EL...", "DIJO QUE COMO SIEMPRE.", "¿Y TU CASA?"] {
            assert!(accents_es(ok).0.is_empty(), "{ok}: {:?}", accents_es(ok).0);
        }
    }

    use super::*;

    #[test]
    fn the_shared_cases() {
        let v: Value = serde_json::from_str(include_str!("../pipeline/psd/testdata/script_cases.json")).unwrap();
        for c in v["cases"].as_array().unwrap() {
            let tags: Vec<String> = serde_json::from_value(c["tags"].clone()).unwrap();
            let got: Vec<Value> = parse(c["text"].as_str().unwrap(), &tags).into_iter().map(|p| json!([p.tag, p.text, p.note, p.page, p.line, p.unknown])).collect();
            assert_eq!(Value::Array(got), c["entries"], "{}", c["name"]);
        }
    }

    fn texts_of(list: &[(&str, &str)]) -> Texts {
        Texts { known: true, by_name: list.iter().map(|(n, w)| (n.to_string(), TextNow { words: w.to_string(), ..Default::default() })).collect(), scale: 1.0 }
    }

    /// A page for the table: its texts `fragment_<k>_1` (k from 1) with these words, as the follow ops leave them.
    struct Pg {
        s: Stored,
        texts: Texts,
        tags: Vec<Tag>,
        ops: Vec<Value>,
        guessed: Option<Guessed>,
    }

    impl Pg {
        /// A guion with an entry per word list, each placed in its own text.
        fn placed(list: &[&str]) -> Pg {
            let mut p = Pg { s: Stored::default(), texts: Texts { known: true, ..Default::default() }, tags: tags(Path::new("/nonexistent")), ops: vec![], guessed: None };
            let text = list.join("\n\n");
            p.write(&text);
            for (i, e) in p.s.entries.iter_mut().enumerate() {
                let name = format!("fragment_{}_1", i + 1);
                p.texts.by_name.insert(name.clone(), TextNow { words: e.text.clone(), ..Default::default() });
                e.layer = Some(format!("lang_es/{name}"));
                e.n = Some(i as u64 + 1);
            }
            p
        }

        fn ask(&mut self, ask: &Asked) -> &mut Pg {
            let w = work_out(&self.s, "es", ask, &self.tags, &[], &self.texts, "u:a", 1, &|_| None);
            for o in &w.follow {
                if o["kind"] == "text" {
                    let name = o["layer"].as_str().unwrap().strip_prefix("lang_es/").unwrap();
                    self.texts.by_name.get_mut(name).unwrap().words = o["data"]["text"].as_str().unwrap().to_string();
                }
            }
            self.ops.clone_from(&w.follow);
            self.guessed = w.guessed;
            self.s = w.stored;
            self
        }

        fn write(&mut self, text: &str) -> &mut Pg {
            self.ask(&Asked { text, ..Asked::default() })
        }

        /// Each entry's text number (0: unplaced).
        fn links(&self) -> Vec<u64> {
            self.s.entries.iter().map(|e| e.layer.as_deref().and_then(fragment_n).unwrap_or(0)).collect()
        }

        /// The words of the text numbered `k`.
        fn on_page(&self, k: u64) -> &str {
            &self.texts.by_name[&format!("fragment_{k}_1")].words
        }

        fn followed(&self) -> Vec<u64> {
            self.ops.iter().filter(|o| o["kind"] == "text").filter_map(|o| fragment_n(o["layer"].as_str()?)).collect()
        }

        fn gone(&self) -> Vec<u64> {
            let mut v: Vec<u64> = self.s.gone.iter().filter_map(|g| fragment_n(&g.layer)).collect();
            v.sort_unstable();
            v
        }
    }

    #[test]
    fn two_people_typing_at_once_both_stay() {
        let dir = std::env::temp_dir().join(format!("capikoma-guion-both-{}-{}", std::process::id(), now_ms()));
        std::fs::create_dir_all(dir.join("w/raw/c1")).unwrap();
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "p1".into(), dir: dir.join("w") };
        let live = crate::liveops::LiveOps::new();
        let w = |text: &str, base: Option<u64>, by: &str| write(&page, "es", &Asked { text, base, ..Asked::default() }, by, &live, &|_| None).unwrap();
        let first = w("TEXTO: uno\n\nTEXTO: dos\n\nTEXTO: tres", None, "ana");
        let v0 = first.stored.version;
        // ---- Ana and Beto, each on their own entry, both from the same version: neither is lost, nobody is told
        let a = w("TEXTO: uno, de Ana\n\nTEXTO: dos\n\nTEXTO: tres", Some(v0), "ana");
        let b = w("TEXTO: uno\n\nTEXTO: dos\n\nTEXTO: tres, de Beto", Some(v0), "beto");
        assert_eq!(b.stored.text, "TEXTO: uno, de Ana\n\nTEXTO: dos\n\nTEXTO: tres, de Beto");
        assert!(b.notice.is_none(), "nothing of Ana's went: {:?}", b.notice);
        assert_eq!(b.stored.entries.iter().map(|e| e.id.clone()).collect::<Vec<_>>(), first.stored.entries.iter().map(|e| e.id.clone()).collect::<Vec<_>>(), "the same three entries");
        // ---- Ana goes on typing before she hears of Beto's (her text still leaves from her own version): his stays
        let a2 = w("TEXTO: uno, de Ana\n\nTEXTO: dos y medio\n\nTEXTO: tres", Some(a.stored.version), "ana");
        assert_eq!(a2.stored.text, "TEXTO: uno, de Ana\n\nTEXTO: dos y medio\n\nTEXTO: tres, de Beto");
        assert!(a2.notice.is_none());
        // ---- a new entry by each, at the same time
        let v = a2.stored.version;
        let now = a2.stored.text.clone();
        w(&format!("{now}\n\nTEXTO: cuatro, de Ana"), Some(v), "ana");
        let b2 = w(&format!("TEXTO: cero, de Beto\n\n{now}"), Some(v), "beto");
        assert_eq!(b2.stored.text, format!("TEXTO: cero, de Beto\n\n{now}\n\nTEXTO: cuatro, de Ana"));
        assert_eq!(b2.stored.entries.len(), 5);
        // ---- the same entry by both: the one writing now keeps theirs there and is told whose version it replaced
        let v = b2.stored.version;
        let now = b2.stored.text.clone();
        w(&now.replace("dos y medio", "dos, de Ana"), Some(v), "ana");
        let b3 = w(&now.replace("dos y medio", "dos, de Beto").replace("cero, de Beto", "cero"), Some(v), "beto");
        assert!(b3.stored.text.contains("dos, de Beto") && !b3.stored.text.contains("dos, de Ana") && b3.stored.text.starts_with("TEXTO: cero\n\n"), "{}", b3.stored.text);
        assert_eq!(b3.notice.as_ref().map(|n| (n["kind"].as_str(), n["by"].as_str())), Some((Some("overwritten"), Some("ana"))));
        // ---- one author's own writes in a row (two tabs of theirs): the last one, as it was
        let v = b3.stored.version;
        w("TEXTO: solo esto", Some(v), "beto");
        let b4 = w(&b3.stored.text, Some(v), "beto");
        assert_eq!(b4.stored.text, b3.stored.text);
        // ---- a version this server no longer remembers (it restarted): the last writer wins, and is told
        let late = w("TEXTO: de Ana, tarde", Some(999_999), "ana");
        assert_eq!(late.stored.text, "TEXTO: de Ana, tarde");
        assert!(late.notice.is_some());
        std::fs::remove_dir_all(dir).ok();
    }

    const SIX: [&str; 6] = ["¡Maldición!", "¿Por qué tú?", "Me quitó la pistola", "Eres astuto", "Soy más rápido que tú", "No lo dejaré así"];

    #[test]
    fn cut_all_and_paste_the_same() {
        let mut p = Pg::placed(&SIX);
        let ids: Vec<String> = p.s.entries.iter().map(|e| e.id.clone()).collect();
        let text = p.s.text.clone();
        p.write("");
        assert!(p.ops.is_empty(), "cutting changes nothing on the page");
        assert_eq!(p.gone(), [1, 2, 3, 4, 5, 6]);
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        assert!(p.ops.is_empty() && p.guessed.is_none(), "the same words: nothing changes, nothing is said");
        assert_eq!(p.s.entries.iter().map(|e| e.id.clone()).collect::<Vec<_>>(), ids);
        assert!(p.s.gone.is_empty());
        // (an edit after it follows, the owner's bug)
        p.write(&text.replace("Eres astuto", "Eres muy astuto"));
        assert_eq!(p.followed(), [4]);
        assert_eq!(p.on_page(4), "Eres muy astuto");
    }

    fn notes_and_words(text: &str) -> (Vec<String>, Vec<String>) {
        let p = parse(text, &["TEXTO".to_string(), "GRITO".to_string()]);
        (p.iter().filter(|x| x.note).map(|x| x.text.clone()).collect(), p.iter().filter(|x| !x.note).map(|x| x.text.clone()).collect())
    }

    #[test]
    fn a_hash_starts_a_comment() {
        assert_eq!(notes_and_words("# ojo\n\nhola"), (vec!["ojo".into()], vec!["hola".into()]));
    }

    #[test]
    fn two_slashes_start_a_comment() {
        assert_eq!(notes_and_words("   // ojo\n\nhola"), (vec!["ojo".into()], vec!["hola".into()]));
    }

    #[test]
    fn two_hashes_stay_a_comment() {
        assert_eq!(notes_and_words("## ojo"), (vec!["ojo".into()], vec![]));
    }

    #[test]
    fn a_comment_inside_an_entry_doesnt_split_it() {
        assert_eq!(notes_and_words("uno\n# ojo\ndos"), (vec!["ojo".into()], vec!["uno\ndos".into()]));
    }

    #[test]
    fn a_tag_makes_it_words() {
        assert_eq!(notes_and_words("GRITO: #1 en ventas").1, ["#1 en ventas"]);
    }

    #[test]
    fn symbols_are_a_comment_unless_escaped() {
        assert_eq!(notes_and_words("#@$%!"), (vec!["@$%!".into()], vec![]));
        assert_eq!(notes_and_words("\\#@$%!").1, ["#@$%!"]);
        assert_eq!(notes_and_words("\\// no\n\\#2").1, ["// no\n#2"]);
        assert_eq!(notes_and_words("GRITO: \\#1").1, ["#1"]);
    }

    #[test]
    fn a_comment_added_keeps_the_links_and_isnt_counted() {
        let mut p = Pg::placed(&["uno bien largo\nsigue", "dos bien largo"]);
        p.write("# al principio\n\nuno bien largo\n// entre sus líneas\nsigue\n\ndos bien largo");
        assert_eq!(p.links(), [1, 2]);
        assert!(p.ops.is_empty() && p.s.gone.is_empty());
        assert_eq!(p.s.entries.len(), 2);
    }

    #[test]
    fn a_rename_skips_comments_and_stays_on_first_lines() {
        assert_eq!(rename_in("# GRITO: nota\nGRITO: a\n# c\nGRITO: b", "GRITO", "X"), "# GRITO: nota\nX: a\n# c\nGRITO: b");
    }

    #[test]
    fn enter_in_the_middle_of_an_entry_leaves_the_text_to_its_first_part() {
        let mut p = Pg::placed(&["¡No! Me quitó la pistola y se fue corriendo", "dos bien largo"]);
        p.write("¡No!\n\nMe quitó la pistola y se fue corriendo\n\ndos bien largo");
        assert_eq!(p.links(), [1, 0, 2]);
        assert_eq!(p.followed(), [1]);
        assert_eq!(p.on_page(1), "¡No!");
    }

    fn point(words: &str, w: f64, h: f64) -> TextNow {
        TextNow { words: words.into(), set: Some(SetText { w, h, widest: widest(words), lines: words.split('\n').count(), size: 20.0 }), ..Default::default() }
    }

    #[test]
    fn a_point_text_keeps_fitting_its_new_words() {
        // (each letter 10 px, each line 20)
        let now = point("NO LO\nDEJARÉ ASÍ", 100.0, 40.0);
        // (a word longer: as wide as it was)
        let f = fit_words("NO LO DEJARÉ JAMÁS", &now, Some((120.0, 120.0)));
        assert!(f.text.lines().all(|l| l.chars().count() as f64 * 10.0 <= 110.0), "{f:?}");
        assert_eq!(f.size, None);
        assert_eq!(f.dy, ((2.0 - f.text.lines().count() as f64) * 20.0 / 2.0).round());
        // (much longer: more lines, the middle where it was)
        let long = "NO LO DEJARÉ ASÍ PORQUE ME HUMILLASTE DELANTE DE TODOS";
        let f = fit_words(long, &now, Some((120.0, 200.0)));
        assert_eq!(f.text.split_whitespace().collect::<Vec<_>>().join(" "), long, "the same words");
        let k = f.text.lines().count();
        assert!(k >= 4 && f.text.lines().all(|l| l.chars().count() <= 12), "{f:?}");
        assert_eq!(f.dy, ((2.0 - k as f64) * 20.0 / 2.0).round());
        // (too long for its balloon: smaller letters, not out of it)
        let f = fit_words(long, &now, Some((120.0, 60.0)));
        let (size, was, ..) = f.size.unwrap();
        assert!(size < 20.0 && was == 20.0, "{f:?}");
        // (the entry's own line breaks win)
        let f = fit_words("NO\nLO DEJARÉ ASÍ", &now, Some((200.0, 200.0)));
        assert_eq!(f.text, "NO\nLO DEJARÉ ASÍ");
        assert_eq!(f.size, None);
        // (a box or a shape reflows by itself)
        let f = fit_words("NO LO DEJARÉ", &TextNow { words: "x".into(), ..Default::default() }, None);
        assert_eq!(f, Fit { text: "NO LO DEJARÉ".into(), size: None, dy: 0.0 });
    }

    #[test]
    fn a_fit_goes_as_ops_and_its_undo_takes_it_back() {
        let mut p = Pg::placed(&["uno bien largo", "dos bien largo"]);
        for n in ["fragment_1_1", "fragment_2_1"] {
            let w = p.texts.by_name[n].words.clone();
            p.texts.by_name.insert(n.to_string(), point(&w, 140.0, 20.0));
        }
        p.write("uno bien largo y mucho más largo\n\ndos bien largo pero mucho más largo aún");
        let kinds: Vec<&str> = p.ops.iter().map(|o| o["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["text", "props", "text", "props"]);
        assert!(p.ops[0]["data"]["text"].as_str().unwrap().contains('\n'));
        assert_eq!(p.s.entries[0].text, "uno bien largo y mucho más largo", "the guion keeps its words");
        let w = undone(&p.s, p.guessed.clone().unwrap().undo.unwrap(), "u:a", 2).unwrap();
        assert!(w.follow.iter().any(|o| o["kind"] == "props" && o["data"]["dy"].as_f64().unwrap() > 0.0));
    }

    #[test]
    fn tags_with_digits_only_when_they_exist() {
        let read = |text: &str, tags: &[&str]| {
            let tags: Vec<String> = tags.iter().map(|t| t.to_string()).collect();
            let p = parse(text, &tags).remove(0);
            (p.tag, p.text, p.unknown)
        };
        assert_eq!(read("SFX1: bam", &["SFX1"]), ("SFX1".into(), "bam".into(), false));
        assert_eq!(read("SFX 1: bam", &["SFX 1"]), ("SFX 1".into(), "bam".into(), false));
        assert_eq!(read("sfx  1: bam", &["SFX 1"]), ("SFX 1".into(), "bam".into(), false), "as any tag, whatever its case and spaces");
        for line in ["A las 12: nos vemos", "Capítulo 3: el regreso", "CAPÍTULO 3: EL REGRESO", "A LAS 12: NOS VEMOS", "SFX1: bam", "12: 30"] {
            assert_eq!(read(line, &["GRITO"]), ("TEXTO".into(), line.into(), false), "{line}");
        }
        assert_eq!(read("12: 30", &["12"]).0, "TEXTO", "a name of digits alone is no tag");
        assert_eq!(read("GRITO: ey", &["NARRACION"]), ("GRITO".into(), "ey".into(), true), "a new tag in capitals, as today");
        let tag = |n: &str| -> Tag { serde_json::from_value(json!({"name": n, "role": ROLES[0], "case": "como está"})).unwrap() };
        assert!(check_tags(&[tag("SFX1")]).is_ok() && check_tags(&[tag("SFX 1 b")]).is_ok());
        for bad in ["12", "SFX-1", "uno dos tres cuatro"] {
            assert!(check_tags(&[tag(bad)]).unwrap_err().contains("con letras y números"), "{bad}");
        }
        assert_eq!(rename_in("SFX1: bam", "SFX1", "SFX2"), "SFX2: bam");
    }

    #[test]
    fn cut_paste_with_one_word_changed() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        p.write("");
        p.write(&text.replace("pistola", "escopeta"));
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(p.followed(), [3]);
        assert_eq!(p.on_page(3), "Me quitó la escopeta");
        assert!(p.guessed.as_ref().is_none_or(|g| g.undo.is_none()), "one text: no toast");
    }

    #[test]
    fn cut_change_all_same_count_goes_in_order_with_one_undo() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        p.write("");
        p.write("uno\n\ndos\n\ntres\n\ncuatro\n\ncinco\n\nseis");
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(p.followed(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(p.on_page(6), "seis");
        let g = p.guessed.clone().unwrap();
        assert_eq!((g.texts, g.step.as_str()), (6, "order"));
        // ---- Deshacer: the page's words and the guion, as before the cut
        let w = undone(&p.s, g.undo.unwrap(), "u:a", 2).unwrap();
        assert_eq!(w.stored.text, text);
        assert_eq!(w.stored.entries.iter().map(|e| e.layer.as_deref().and_then(fragment_n).unwrap_or(0)).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(w.follow.len(), 6);
        assert_eq!(w.follow[0]["data"]["text"], "¡Maldición!");
        assert_eq!(w.follow[0]["data"]["guion"], true);
        // (only from that version)
        let mut later = p.s.clone();
        later.version += 1;
        assert_eq!(undone(&later, g.undo.unwrap(), "u:a", 2).err(), Some(UndoRefused::Changed));
    }

    #[test]
    fn cut_change_all_one_more_doesnt_guess() {
        let mut p = Pg::placed(&SIX);
        p.write("");
        p.write("uno\n\ndos\n\ntres\n\ncuatro\n\ncinco\n\nseis\n\nsiete");
        assert_eq!(p.links(), [0, 0, 0, 0, 0, 0, 0]);
        assert!(p.ops.is_empty());
        assert_eq!(p.gone(), [1, 2, 3, 4, 5, 6], "the texts stay, remembered");
    }

    #[test]
    fn cut_change_some_one_more_pairs_what_is_alike() {
        let mut p = Pg::placed(&SIX);
        p.write("");
        p.write("¡Maldicion, no!\n\nnueva del todo\n\nMe quitó la pistola ayer\n\nEres astuto y cruel\n\nSoy más rápido que tú, sí\n\nNo lo dejaré así jamás\n\notra nueva");
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6, 0], "the first five by words; between them, order");
        assert_eq!(p.on_page(2), "nueva del todo");
    }

    #[test]
    fn three_inserted_in_the_middle_are_unplaced_and_nothing_shifts() {
        let mut p = Pg::placed(&SIX);
        let (a, b) = p.s.text.split_once("\n\nEres astuto").map(|(a, b)| (a.to_string(), b.to_string())).unwrap();
        p.write(&format!("{a}\n\nnueva una\n\nnueva dos\n\nnueva tres\n\nEres astuto{b}"));
        assert_eq!(p.links(), [1, 2, 3, 0, 0, 0, 4, 5, 6]);
        assert!(p.ops.is_empty());
    }

    #[test]
    fn a_line_deleted_stays_on_the_page_and_comes_back_pasted() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        p.write(&text.replace("Me quitó la pistola\n\n", ""));
        assert_eq!(p.links(), [1, 2, 4, 5, 6]);
        assert!(p.ops.is_empty(), "its text stays");
        assert_eq!(p.gone(), [3]);
        // (some writes later)
        let t = p.s.text.replace("Eres astuto", "Eres astuto, sí");
        p.write(&t);
        assert_eq!(p.followed(), [4]);
        assert_eq!(p.gone(), [3]);
        let t = p.s.text.replace("¿Por qué tú?\n\n", "¿Por qué tú?\n\nMe quitó la pistola\n\n");
        p.write(&t);
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        assert!(p.ops.is_empty());
    }

    #[test]
    fn two_lines_swapped_each_keep_their_own() {
        let mut p = Pg::placed(&["uno bien largo", "dos bien largo", "tres bien largo"]);
        p.write("dos bien largo\n\nuno bien largo\n\ntres bien largo");
        assert_eq!(p.links(), [2, 1, 3]);
        assert!(p.ops.is_empty());
    }

    #[test]
    fn the_same_words_in_two_balloons_keep_each_its_own_by_order() {
        let mut p = Pg::placed(&["¡No!", "Hola, qué tal", "¡No!", "Adiós"]);
        let text = p.s.text.clone();
        p.write("");
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 3, 4]);
        // (one taken out: the first in order stays with the first)
        p.write("¡No!\n\nHola, qué tal\n\nAdiós");
        assert_eq!(p.links(), [1, 2, 4]);
        assert_eq!(p.gone(), [3]);
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 3, 4]);
    }

    #[test]
    fn a_tag_changed_stays_linked_and_the_text_takes_its_look() {
        let mut p = Pg::placed(&["TEXTO: Hola a todos", "TEXTO: Adiós a todos"]);
        p.write("GRITO: Hola a todos\n\nTEXTO: Adiós a todos");
        assert_eq!(p.links(), [1, 2]);
        assert_eq!(p.s.entries[0].tag, "GRITO");
        assert_eq!(p.followed(), Vec::<u64>::new(), "the same words");
        assert_eq!(p.ops.iter().map(|o| o["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["style"]);
        // (cut, then pasted under another tag)
        p.write("");
        p.write("NOTA: Hola a todos\n\nTEXTO: Adiós a todos");
        assert_eq!(p.links(), [1, 2]);
        // (a tag in capitals: its case goes to the page)
        p.tags.iter_mut().find(|t| t.name == "GRITO").unwrap().case = "MAYÚSCULAS".into();
        p.write("GRITO: Hola a todos\n\nTEXTO: Adiós a todos");
        assert_eq!(p.followed(), [1]);
        assert_eq!(p.on_page(1), "HOLA A TODOS");
        // (the entry's words seen with no case: nothing moves after it)
        p.write("GRITO: Hola a todos\n\nTEXTO: Adiós a todos");
        assert!(p.ops.is_empty());
    }

    #[test]
    fn a_whole_block_moved_keeps_its_texts() {
        let mut p = Pg::placed(&SIX);
        p.write("Eres astuto\n\nSoy más rápido que tú\n\nNo lo dejaré así\n\n¡Maldición!\n\n¿Por qué tú?\n\nMe quitó la pistola");
        assert_eq!(p.links(), [4, 5, 6, 1, 2, 3]);
        assert!(p.ops.is_empty());
    }

    #[test]
    fn an_empty_guion_for_many_writes_loses_nothing() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        for _ in 0..5 {
            p.write("");
            p.write("   \n\n");
        }
        assert_eq!(p.gone(), [1, 2, 3, 4, 5, 6]);
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        // (and a way back past all of those)
        p.write("");
        p.write("");
        p.write("a a a\n\nb b b\n\nc c c\n\nd d d\n\ne e e\n\nf f f");
        let w = undone(&p.s, p.guessed.clone().unwrap().undo.unwrap(), "u:a", 2).unwrap();
        assert_eq!(w.stored.text, text);
    }

    #[test]
    fn a_text_deleted_on_the_page_while_its_entry_is_gone_is_forgotten() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        p.write("");
        p.texts.by_name.remove("fragment_3_1");
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 0, 4, 5, 6]);
        assert!(p.gone().is_empty());
        // (deleted while its entry is there: unplaced by the next write)
        p.texts.by_name.remove("fragment_5_1");
        p.write(&text);
        assert_eq!(p.links(), [1, 2, 0, 4, 0, 6]);
        // (nothing known about the page: nothing forgotten)
        p.texts = Texts::default();
        p.write("");
        assert_eq!(p.gone(), [1, 2, 4, 6]);
    }

    #[test]
    fn a_text_edited_on_the_canvas_doesnt_follow_until_linked_again() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        let op = json!({"layer": "lang_es/fragment_2_1", "kind": "text", "data": {"text": "Lo mío"}});
        assert!(apply_seen(&mut p.s, &[&op], &p.tags, &[], &p.texts, "es"));
        assert!(p.s.entries[1].edited);
        p.texts.by_name.get_mut("fragment_2_1").unwrap().words = "Lo mío".into();
        p.write(&text.replace("¿Por qué tú?", "¿Por qué él?"));
        assert!(p.ops.is_empty(), "it doesn't follow");
        assert_eq!(p.on_page(2), "Lo mío");
        // (cut and pasted: the same)
        let t = p.s.text.clone();
        p.write("");
        p.write(&t);
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6]);
        assert!(p.s.entries[1].edited && p.ops.is_empty());
        // (Enlazar on it: follows again, the guion's words win)
        p.ask(&Asked { text: &t, link: &[Link { entry: 1, layer: Some("lang_es/fragment_2_1".into()) }], ..Asked::default() });
        assert!(!p.s.entries[1].edited);
        assert_eq!(p.on_page(2), "¿Por qué él?");
        assert!(p.guessed.as_ref().unwrap().undo.is_some());
        // (the canvas typing the entry's own words again ends `edited`)
        let op = json!({"layer": "lang_es/fragment_3_1", "kind": "text", "data": {"text": "OTRO"}});
        apply_seen(&mut p.s, &[&op], &p.tags, &[], &p.texts, "es");
        assert!(p.s.entries[2].edited);
        let op = json!({"layer": "lang_es/fragment_3_1", "kind": "text", "data": {"text": "ME QUITÓ\nLA PISTOLA"}});
        apply_seen(&mut p.s, &[&op], &p.tags, &[], &p.texts, "es");
        assert!(!p.s.entries[2].edited);
    }

    #[test]
    fn pins_are_kept_beside_the_words() {
        let tags = tags(Path::new("/nonexistent"));
        let its: Vec<Item> = (1..=4).map(|n| Item { n, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }).collect();
        let texts = Texts { known: true, ..Default::default() };
        let go = |old: &Stored, ask: &Asked| work_out(old, "es", ask, &tags, &its, &texts, "u:a", 1, &|_| None).stored;
        // (said with the text: one per entry, notes aside; the text keeps none of them)
        let text = "GRITO: ¡Oye!\n\n# nota\n\nhola\n\nTEXTO: adiós";
        let s = go(&Stored::default(), &Asked { text, pins: Some(&[Some(3), None, Some(1)]), ..Asked::default() });
        assert_eq!(s.entries.iter().map(|e| e.item).collect::<Vec<_>>(), [Some(3), None, Some(1)]);
        assert_eq!(s.text, text);
        assert_eq!(links(&s, &its, &texts, "es").iter().map(|x| x.0).collect::<Vec<_>>(), [Some(3), Some(2), Some(1)]);
        // (not said, an older app or a text alone: each entry keeps the pin of the one it was)
        let s = go(&s, &Asked { text: "GRITO: ¡Oye, tú!\n\nhola\n\nTEXTO: adiós", ..Asked::default() });
        assert_eq!(s.entries.iter().map(|e| e.item).collect::<Vec<_>>(), [Some(3), None, Some(1)]);
        // (said: as said, also none)
        let s = go(&s, &Asked { text: "GRITO: ¡Oye, tú!\n\nhola\n\nTEXTO: adiós", pins: Some(&[None, Some(2), Some(1)]), ..Asked::default() });
        assert_eq!(s.entries.iter().map(|e| e.item).collect::<Vec<_>>(), [None, Some(2), Some(1)]);
        // (`N| ` is words now)
        let s = go(&s, &Asked { text: "3| hola", pins: Some(&[None]), ..Asked::default() });
        assert_eq!((s.entries[0].text.as_str(), s.entries[0].item), ("3| hola", None));
        assert_eq!(entry_count("3| hola\n\n# x\n\nb", &[]), 2);
    }

    #[test]
    fn enlazar_sets_the_pin_and_unlinking_clears_it() {
        let tags = tags(Path::new("/nonexistent"));
        let its: Vec<Item> = (1..=3).map(|n| Item { n, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }).collect();
        let texts = texts_of(&[("fragment_3_1", "uno"), ("nota", "suelta")]);
        let go = |old: &Stored, ask: &Asked| work_out(old, "es", ask, &tags, &its, &texts, "u:a", 1, &|_| None).stored;
        let text = "uno\n\ndos";
        let s = go(&Stored::default(), &Asked { text, pins: Some(&[None, None]), ..Asked::default() });
        let s = go(&s, &Asked { text, pins: Some(&[None, None]), link: &[Link { entry: 1, layer: Some("lang_es/fragment_3_1".into()) }], ..Asked::default() });
        assert_eq!((s.entries[1].item, s.entries[1].n), (Some(3), Some(3)));
        // (a text out of every item: linked, no pin)
        let s2 = go(&s, &Asked { text, pins: Some(&[None, Some(3)]), link: &[Link { entry: 0, layer: Some("lang_es/nota".into()) }], ..Asked::default() });
        assert_eq!((s2.entries[0].item, s2.entries[1].item), (None, Some(3)));
        let s = go(&s, &Asked { text, pins: Some(&[None, Some(3)]), link: &[Link { entry: 1, layer: None }], ..Asked::default() });
        assert_eq!((s.entries[1].item, s.entries[1].layer.as_deref()), (None, None));
    }

    #[test]
    fn the_pins_leave_the_text_once() {
        let root = std::env::temp_dir().join(format!("capikoma-pins-{}-{}", std::process::id(), now_ms()));
        struct Gone(PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _gone = Gone(root.clone());
        let d = root.as_path();
        let dir = d.join("obra/.capikoma/script/c1/sub");
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |id: &str, tag: &str, text: &str, item: Option<u64>| {
            let mut v = json!({"id": id, "tag": tag, "text": text, "layer": "lang_es/fragment_9_1", "extra": 1});
            if let Some(n) = item {
                v["item"] = json!(n);
            }
            v
        };
        let text = "# nota\n3| TEXTO: Ahí\r\nsigue\n\n4|GRITO: ¡NO!\n\nsin pin\n\n  12 | fin";
        let rec = json!({"text": text, "version": 7, "by": "u:luis", "entries": [entry("e1", "TEXTO", "Ahí\nsigue", Some(3)), entry("e2", "GRITO", "¡NO!", Some(4)), entry("e3", "TEXTO", "sin pin", None), entry("e4", "TEXTO", "fin", None)],
            "undo": {"version": 7, "snap": {"text": "1| a", "entries": [entry("e1", "TEXTO", "a", Some(1))]}, "back": []}, "future_field": [1, 2]});
        let f = dir.join("p001.es.json");
        std::fs::write(&f, serde_json::to_vec_pretty(&rec).unwrap()).unwrap();
        let plain = dir.join("p002.es.json");
        let untouched = serde_json::to_vec_pretty(&json!({"text": "hola", "version": 1, "entries": [entry("e1", "TEXTO", "hola", None)]})).unwrap();
        std::fs::write(&plain, &untouched).unwrap();
        std::fs::write(dir.join("p003.es.json"), b"{not json").unwrap();
        let m = move_pins_in(d);
        assert_eq!((m.read, m.changed, m.pins, m.bad), (3, 1, 4, 1));
        let v: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
        assert_eq!(v["text"], "# nota\nTEXTO: Ahí\r\nsigue\n\nGRITO: ¡NO!\n\nsin pin\n\nfin");
        assert_eq!(v["entries"].as_array().unwrap().iter().map(|e| e["item"].as_u64()).collect::<Vec<_>>(), [Some(3), Some(4), None, Some(12)]);
        assert_eq!(v["undo"]["snap"]["text"], "a");
        // (nothing else changes: the other fields, the entries' words, a file with no pins, one unreadable)
        let mut was = rec.clone();
        for k in ["text", "entries", "undo"] {
            was.as_object_mut().unwrap().remove(k);
        }
        let mut now = v.clone();
        for k in ["text", "entries", "undo"] {
            now.as_object_mut().unwrap().remove(k);
        }
        assert_eq!(now, was);
        assert_eq!(v["entries"][0]["text"], "Ahí\nsigue");
        assert_eq!(v["entries"][0]["extra"], 1);
        assert_eq!(std::fs::read(&plain).unwrap(), untouched);
        assert_eq!(std::fs::read(dir.join("p003.es.json")).unwrap(), b"{not json");
        // (the record still reads as a stored guion; once moved, nothing more to move)
        let s: Stored = serde_json::from_value(v).unwrap();
        assert_eq!(parse(&s.text, &[]).iter().filter(|p| !p.note).count(), s.entries.len());
        let again = move_pins_in(d);
        assert_eq!((again.read, again.changed, again.pins, again.bad), (3, 0, 0, 1));
        // (3.57.0's heal in the deploy's seconds: the same version, its entries rewritten from the text, no items; once
        // it is gone they come back. Written since, or an entry's words changed: left as they are)
        let mut healed = serde_json::from_slice::<Value>(&std::fs::read(&f).unwrap()).unwrap();
        for e in healed["entries"].as_array_mut().unwrap() {
            e.as_object_mut().unwrap().remove("item");
        }
        healed["entries"][1]["text"] = json!("¡NO, NO!");
        std::fs::write(&f, serde_json::to_vec_pretty(&healed).unwrap()).unwrap();
        assert_eq!(kept_after_deploy(&m), 2);
        let v: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
        assert_eq!(v["entries"].as_array().unwrap().iter().map(|e| e["item"].as_u64()).collect::<Vec<_>>(), [Some(3), None, None, Some(12)]);
        healed["version"] = json!(8);
        std::fs::write(&f, serde_json::to_vec_pretty(&healed).unwrap()).unwrap();
        assert_eq!(kept_after_deploy(&m), 0);
        // (at the start, once in the library's life)
        std::fs::write(&f, serde_json::to_vec_pretty(&rec).unwrap()).unwrap();
        move_all_pins(d);
        assert!(d.join(".capikoma/pins-moved").exists());
        std::fs::write(&f, serde_json::to_vec_pretty(&rec).unwrap()).unwrap();
        move_all_pins(d);
        assert_eq!(serde_json::from_slice::<Value>(&std::fs::read(&f).unwrap()).unwrap()["text"], text, "a second start moves nothing");
    }

    #[test]
    fn short_entries_order_decides_never_likeness() {
        let mut p = Pg::placed(&["NO", "SI", "YA"]);
        p.write("");
        p.write("SI\n\nNO\n\nYA");
        assert_eq!(p.links(), [2, 1, 3], "the same words, each its own");
        // (changed, same count: by order, "NO" and "SÍ" alike or not)
        p.write("AH\n\nEH\n\nOH");
        assert_eq!(p.links(), [2, 1, 3]);
        assert_eq!(p.followed().len(), 3);
        // (changed, one more: nothing is alike under SIMILAR_MIN)
        p.write("");
        p.write("UY\n\nOK\n\nJA\n\nJE");
        assert_eq!(p.links(), [0, 0, 0, 0]);
        assert_eq!(similarity("NO", "SI"), 0.0);
        assert_eq!(similarity("¡NO!", "no"), 1.0);
    }

    #[test]
    fn a_page_broken_before_heals_with_its_very_words() {
        // (the owner's page: entries with nothing, the page's texts with their words, lines broken and in capitals)
        let mut p = Pg { s: Stored::default(), texts: texts_of(&[("fragment_1_1", "¡VOY A\nPARTI-\nCIPAR!"), ("fragment_2_1", "Adiós a todos")]), tags: tags(Path::new("/nonexistent")), ops: vec![], guessed: None };
        p.s.text = "¡Voy a participar!\n\nAdiós a todos".into();
        p.s.entries = vec![Entry { id: "e1".into(), tag: "TEXTO".into(), text: "¡Voy a participar!".into(), layer: None, ..Default::default() }, Entry { id: "e2".into(), tag: "TEXTO".into(), text: "Adiós a todos".into(), ..Default::default() }];
        p.s.gone = vec![Gone { layer: "lang_es/fragment_1_1".into(), ..Default::default() }, Gone { layer: "lang_es/fragment_2_1".into(), ..Default::default() }];
        let t = p.s.text.clone();
        p.write(&t);
        assert_eq!(p.links(), [1, 2]);
        assert!(p.ops.is_empty(), "nothing on the page moves");
    }

    #[test]
    fn enlazar_swaps_and_unlinks_the_text_staying() {
        let mut p = Pg::placed(&["uno bien largo", "dos bien largo", "tres bien largo"]);
        let t = p.s.text.clone();
        // (entry 1 to the text of entry 2: entry 2 unplaced, entry 1's text without an entry, the words the guion's)
        p.ask(&Asked { text: &t, link: &[Link { entry: 0, layer: Some("lang_es/fragment_2_1".into()) }], ..Asked::default() });
        assert_eq!(p.links(), [2, 0, 3]);
        assert_eq!(p.gone(), [1]);
        assert_eq!(p.on_page(2), "uno bien largo");
        // (its undo)
        let w = undone(&p.s, p.guessed.clone().unwrap().undo.unwrap(), "u:a", 2).unwrap();
        assert_eq!(w.follow[0]["data"]["text"], "dos bien largo");
        assert_eq!(w.stored.entries.iter().map(|e| e.layer.as_deref().and_then(fragment_n).unwrap_or(0)).collect::<Vec<_>>(), [1, 2, 3]);
        // (unlinked: the text stays, nothing goes to the page)
        let mut p = Pg::placed(&["uno bien largo", "dos bien largo"]);
        let t = p.s.text.clone();
        p.ask(&Asked { text: &t, link: &[Link { entry: 1, layer: None }], ..Asked::default() });
        assert_eq!(p.links(), [1, 0]);
        assert_eq!(p.gone(), [2]);
        assert!(p.ops.is_empty());
        // (nothing takes it back by itself: its very words, an edit, a cut and a paste; only by hand)
        p.write(&t);
        assert_eq!(p.links(), [1, 0]);
        p.write("");
        p.write(&t);
        assert_eq!(p.links(), [1, 0]);
        p.write("uno bien largo\n\ndos bien largo, sí");
        assert_eq!(p.links(), [1, 0]);
        assert!(p.ops.is_empty());
        let t = p.s.text.clone();
        p.ask(&Asked { text: &t, link: &[Link { entry: 1, layer: Some("lang_es/fragment_2_1".into()) }], ..Asked::default() });
        assert_eq!(p.links(), [1, 2]);
        assert_eq!(p.on_page(2), "dos bien largo, sí");
        assert!(p.gone().is_empty());
        // (a swap's text left over isn't given to the entry left over by the next write)
        let mut q = Pg::placed(&["uno bien largo", "dos bien largo"]);
        let t = q.s.text.clone();
        q.ask(&Asked { text: &t, link: &[Link { entry: 0, layer: Some("lang_es/fragment_2_1".into()) }], ..Asked::default() });
        assert_eq!(q.links(), [2, 0]);
        q.write(&t);
        assert_eq!(q.links(), [2, 0]);
        assert_eq!(q.on_page(1), "uno bien largo");
    }

    #[test]
    fn enlazar_en_orden_is_many_links_one_undo() {
        let mut p = Pg::placed(&SIX);
        p.write("");
        p.write("uno\n\ndos\n\ntres\n\ncuatro\n\ncinco\n\nseis\n\nsiete");
        let t = p.s.text.clone();
        let link: Vec<Link> = (0..6).map(|k| Link { entry: k, layer: Some(format!("lang_es/fragment_{}_1", k + 1)) }).collect();
        p.ask(&Asked { text: &t, link: &link, ..Asked::default() });
        assert_eq!(p.links(), [1, 2, 3, 4, 5, 6, 0]);
        assert_eq!(p.on_page(4), "cuatro");
        let g = p.guessed.clone().unwrap();
        assert_eq!((g.texts, g.step.as_str()), (6, "link"));
        let w = undone(&p.s, g.undo.unwrap(), "u:a", 2).unwrap();
        assert_eq!(w.follow.iter().find(|o| o["layer"] == "lang_es/fragment_4_1").unwrap()["data"]["text"], "Eres astuto");
        assert!(w.stored.entries.iter().all(|e| e.layer.is_none()), "unplaced again, as they were");
        assert_eq!(w.stored.gone.len(), 6);
    }

    #[test]
    fn a_paste_on_the_page_links_without_touching_its_words() {
        // (Pegar with only the selected words: the layer holds a part of the entry)
        let mut p = Pg { s: Stored::default(), texts: Texts { known: true, ..Default::default() }, tags: tags(Path::new("/nonexistent")), ops: vec![], guessed: None };
        p.write("Hola a todos los presentes");
        p.texts.by_name.insert("fragment_1_1".into(), TextNow { words: "Hola".into(), ..Default::default() });
        let m: serde_json::Map<String, Value> = [(p.s.entries[0].id.clone(), json!("lang_es/fragment_1_1"))].into_iter().collect();
        let t = p.s.text.clone();
        p.ask(&Asked { text: &t, placed: Some(&m), ..Asked::default() });
        assert_eq!(p.links(), [1]);
        assert!(p.ops.is_empty() && p.s.gone.is_empty());
        // (its undo: the layer gone, the entry unplaced)
        let m: serde_json::Map<String, Value> = [(p.s.entries[0].id.clone(), Value::Null)].into_iter().collect();
        p.texts.by_name.clear();
        p.ask(&Asked { text: &t, placed: Some(&m), ..Asked::default() });
        assert_eq!(p.links(), [0]);
    }

    #[test]
    fn a_tool_lettered_page_keeps_links_made_by_the_item_order() {
        // (entries with no stored layer, each the k-th item's text: inserting one shifts nothing)
        let its: Vec<Item> = (1..=3).map(|n| Item { n, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }).collect();
        let texts = texts_of(&[("fragment_1_1", "UNO"), ("fragment_2_1", "DOS"), ("fragment_3_1", "TRES")]);
        let tags = tags(Path::new("/nonexistent"));
        let e = |id: &str, t: &str| Entry { id: id.into(), tag: "TEXTO".into(), text: t.into(), ..Default::default() };
        let old = Stored { text: "UNO\n\nDOS\n\nTRES".into(), version: 1, next: 3, entries: vec![e("e1", "UNO"), e("e2", "DOS"), e("e3", "TRES")], ..Default::default() };
        let ask = Asked { text: "UNO\n\nnueva\n\nDOS\n\nTRES", ..Asked::default() };
        let w = work_out(&old, "es", &ask, &tags, &its, &texts, "u:a", 1, &|_| None);
        let got: Vec<Option<u64>> = w.stored.entries.iter().map(|e| e.layer.as_deref().and_then(fragment_n)).collect();
        assert_eq!(got, [Some(1), None, Some(2), Some(3)]);
        assert!(w.follow.is_empty());
        // (the new one doesn't take an item with a text)
        assert_eq!(links(&w.stored, &its, &texts, "es")[1], (None, None));
    }

    #[test]
    fn notes_page_marks_and_line_breaks_are_no_entries() {
        let mut p = Pg::placed(&["uno bien largo", "dos bien largo"]);
        p.write("página 3\nuno bien\nlargo\n## una nota\n\ndos bien largo");
        assert_eq!(p.links(), [1, 2]);
        // (a line break inside: the same words, though the entry says it: the page takes the break)
        assert_eq!(p.followed(), [1]);
        assert_eq!(p.on_page(1), "uno bien\nlargo");
        assert!(p.guessed.is_none());
    }

    #[test]
    fn another_authors_write_reconciles_from_the_store_now() {
        let mut p = Pg::placed(&SIX);
        let text = p.s.text.clone();
        p.write(""); // (someone else cut everything)
        p.s.by = "u:ana".into();
        let w = work_out(&p.s, "es", &Asked { text: &text, base: Some(1), ..Asked::default() }, &p.tags, &[], &p.texts, "u:luis", 1, &|_| None);
        assert_eq!(w.notice.unwrap()["by"], "u:ana");
        assert_eq!(w.stored.entries.iter().filter(|e| e.layer.is_some()).count(), 6, "no link lost");
        assert!(w.follow.is_empty());
    }

    #[test]
    fn a_tag_renamed_reaches_what_left_the_guion() {
        let work = std::env::temp_dir().join(format!("capikoma-renamed-{}", std::process::id()));
        let dir = work.join(".capikoma").join("script").join("t01");
        std::fs::create_dir_all(&dir).unwrap();
        let s = Stored { gone: vec![Gone { layer: "lang_es/fragment_1_1".into(), tag: "GRITO".into(), text: "x".into(), ..Default::default() }], ..Default::default() };
        std::fs::write(dir.join("p001.es.json"), serde_json::to_vec(&s).unwrap()).unwrap();
        let with = |tag: &str| {
            let s: Stored = serde_json::from_slice(&std::fs::read(dir.join("p001.es.json")).unwrap()).unwrap();
            layers_with_tag(&s, &[], &Texts::default(), "es", tag)
        };
        assert_eq!(with("GRITO"), ["lang_es/fragment_1_1"]);
        assert_eq!(rename_everywhere(&work, "GRITO", "ALARIDO"), 1);
        assert_eq!(with("ALARIDO"), ["lang_es/fragment_1_1"]);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn a_hundred_entries_stay_imperceptible() {
        let words = |k: usize| format!("Esta es la entrada número {k} del guion, con palabras de verdad {}", k * 7919);
        let list: Vec<String> = (0..100).map(words).collect();
        let refs: Vec<&str> = list.iter().map(String::as_str).collect();
        let mut p = Pg::placed(&refs);
        let text = p.s.text.clone();
        p.write("");
        let t = std::time::Instant::now();
        p.write(&text);
        let exact = t.elapsed();
        assert_eq!(p.links(), (1..=100).collect::<Vec<u64>>());
        // (the worst: everything changed, one more, compared word by word)
        p.write("");
        let other: Vec<String> = (0..101).map(|k| format!("Otra frase distinta {k} sin nada que ver {}", k * 31)).collect();
        let t = std::time::Instant::now();
        p.write(&other.join("\n\n"));
        let worst = t.elapsed();
        eprintln!("100 entries: same {exact:?}, all changed and one more {worst:?}");
        assert!(worst.as_millis() < if cfg!(debug_assertions) { 1500 } else { 100 }, "{worst:?}");
    }

    #[test]
    fn the_texts_of_a_tag_in_every_guion() {
        let work = std::env::temp_dir().join(format!("capikoma-tagged-{}", std::process::id()));
        let dir = work.join(".capikoma").join("script");
        let e = |tag: &str, n: Option<u64>, layer: Option<&str>| Entry { tag: tag.into(), n, layer: layer.map(str::to_string), ..Default::default() };
        let put = |ch: &str, f: &str| {
            std::fs::create_dir_all(dir.join(ch)).unwrap();
            std::fs::write(dir.join(ch).join(f), serde_json::to_vec(&Stored::default()).unwrap()).unwrap();
        };
        put("t01", "p001.es.json");
        put("t01", "p001.en.json");
        put("t02", "p010.es.json");
        assert_eq!(
            pages_with_guion(&work),
            [("t01".to_string(), "p001".to_string(), vec!["en".to_string(), "es".to_string()]), ("t02".to_string(), "p010".to_string(), vec!["es".to_string()])]
        );
        let _ = std::fs::remove_dir_all(&work);
        // a placed entry says its layer, one a tool lettered its item's first text; TEXTO has the texts no entry says too
        let s = Stored { entries: vec![e("GRITO", None, Some("lang_es/mio")), e("Gritó", Some(2), None), e("TEXTO", Some(3), None), e("grito", Some(9), None)], ..Default::default() };
        let layers = texts_of(&[("mio", "x"), ("fragment_2_1", "x"), ("fragment_3_1", "x"), ("libre", "x")]);
        assert_eq!(layers_with_tag(&s, &[], &layers, "es", "GRITO"), ["lang_es/mio", "lang_es/fragment_2_1"]);
        assert_eq!(layers_with_tag(&s, &[], &layers, "es", "texto"), ["lang_es/fragment_3_1", "lang_es/libre"]);
        assert!(layers_with_tag(&s, &[], &layers, "es", "NADA").is_empty());
    }

    #[test]
    fn a_rename_rewrites_first_lines_only() {
        let t = "GRITO: ¡Oye!\nGRITO: no es un tag aquí\n\nnarración:\nfin\n\n## GRITO: nota";
        assert_eq!(rename_in(t, "GRITO", "ALARIDO"), "ALARIDO: ¡Oye!\nGRITO: no es un tag aquí\n\nnarración:\nfin\n\n## GRITO: nota");
        assert!(rename_in(t, "NARRACION", "VOZ").contains("\nVOZ:\nfin"));
    }

    #[test]
    fn placed_entries_keep_their_item_the_rest_take_the_free_ones() {
        let e = |id: &str, n: Option<u64>, layer: Option<&str>| Entry { id: id.into(), n, layer: layer.map(str::to_string), ..Default::default() };
        let s = Stored { entries: vec![e("a", None, None), e("b", Some(2), Some("lang_es/fragment_2_2")), e("c", None, Some("lang_es/guion_c")), e("d", None, None)], ..Default::default() };
        let items: Vec<Item> = (1..=4).map(|n| Item { n, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }).collect();
        let layers = texts_of(&[("fragment_3_1", "x")]);
        let got = links(&s, &items, &layers, "es");
        assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), [Some(1), Some(2), None, Some(3)]);
        assert_eq!(got[3].1.as_deref(), Some("lang_es/fragment_3_1"));
        assert_eq!(got[0].1, None, "no layer made for item 1 yet");
    }

    #[test]
    fn pinned_entries_take_their_item_and_never_shift_the_rest() {
        // (QP3 dn p001: entries written for in_art items 3 and 6 put every later one an item off)
        let p = parse("SFX: FLAP\n\nTEXTO: death\n\nGRITO: ¡NO!\n\nMUERTE", &["SFX".into(), "TEXTO".into(), "GRITO".into()]);
        let pins = [Some(1), Some(3), None, Some(5)];
        let s = Stored { entries: p.iter().zip(pins).enumerate().map(|(i, (x, item))| Entry { id: format!("e{i}"), tag: x.tag.clone(), text: x.text.clone(), item, ..Default::default() }).collect(), ..Default::default() };
        let items: Vec<Item> = [1, 2, 4, 5].into_iter().map(|n| Item { n, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }).collect();
        let got = links(&s, &items, &Texts::default(), "es");
        assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), [Some(1), None, Some(2), Some(5)], "3 takes no entry: the next free one is 2");
        let names = vec!["TEXTO".to_string(), "GRITO".to_string()];
        assert_eq!(retag_line("TEXTO: hola\n\n# nota\nGRITO: uno\ndos\n\nsin etiqueta", 1, "NARRACION", &names).unwrap(), "TEXTO: hola\n\n# nota\nNARRACION: uno\ndos\n\nsin etiqueta");
        assert_eq!(retag_line("sin etiqueta", 0, "GRITO", &names).unwrap(), "GRITO: sin etiqueta");
        assert!(retag_line("a", 3, "GRITO", &names).is_none());
        assert!(Room { lines: 4, chars: 1 }.doubtful(None), "4 lines of 1 is no measure");
        assert!(Room { lines: 29, chars: 42 }.doubtful(Some("IT...")), "29 lines for one word");
        assert!(!Room { lines: 2, chars: 29 }.doubtful(Some("WHAT BROUGHT THIS ON?")));
    }

    #[test]
    fn a_layer_linked_to_one_entry_never_places_another() {
        // (b pasted out of every item as fragment_1_1, the name the save gives: a takes item 1 in reading order, and
        // item 1's first text is b's, not a's)
        let e = |id: &str, layer: Option<&str>| Entry { id: id.into(), layer: layer.map(str::to_string), ..Default::default() };
        let s = Stored { entries: vec![e("a", None), e("b", Some("lang_es/fragment_1_1"))], ..Default::default() };
        let items = vec![Item { n: 1, bx: [0.0; 4], kind: String::new(), lh: None, room: None, text: None }];
        let layers = texts_of(&[("fragment_1_1", "x")]);
        let got = links(&s, &items, &layers, "es");
        assert_eq!(got[0], (Some(1), None));
        assert_eq!(got[1], (None, Some("lang_es/fragment_1_1".into())));
        assert_eq!(fragment_n("lang_es/fragment_12_3"), Some(12));
        assert_eq!(fragment_n("lang_es/Entonces él se alejó..."), None);
        assert_eq!(fragment_n("fragment_2_x"), None);
    }

    #[test]
    fn another_authors_version_overwritten_is_told() {
        let old = Stored { version: 3, by: "u:ana".into(), ..Default::default() };
        assert_eq!(stale(&old, Some(2), "u:luis", "es").unwrap()["by"], "u:ana");
        assert!(stale(&old, Some(3), "u:luis", "es").is_none(), "from the version now");
        assert!(stale(&old, Some(2), "u:ana", "es").is_none(), "their own");
        assert!(stale(&old, None, "u:luis", "es").is_none(), "no base said: last writer wins quietly");
    }

    #[test]
    fn tags_checked() {
        let mut t = tags(Path::new("/nonexistent"));
        assert_eq!(t.len(), DEFAULT_TAGS.len());
        assert!(check_tags(&t).is_ok());
        for bad in ["../../etc/passwd", "/etc/passwd", "C:\\x.ttf"] {
            let mut x = t.clone();
            x[1].font = bad.into();
            assert!(check_tags(&x).is_err(), "{bad}");
            let mut x = t.clone();
            x[1].fallback = Some(bad.into());
            assert!(check_tags(&x).is_err(), "{bad}");
        }
        t[1].name = "texto".into();
        assert!(check_tags(&t).is_err(), "two alike");
        t[1].name = "UN GRITO FUERTE YA".into();
        assert!(check_tags(&t).is_err(), "four words");
        assert_eq!(Tag { case: "MAYÚSCULAS".into(), ..t[0].clone() }.cased("¡oye, tú!"), "¡OYE, TÚ!");
    }

    // ---- one-time: remove after 2026-11-14, with the move

    fn lib_work(rules: &str, tags: Option<&[Tag]>) -> PathBuf {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!("capikoma-move-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("rules.yaml"), rules).unwrap();
        if let Some(t) = tags {
            save_tags(&d, t).unwrap();
        }
        d
    }

    #[test]
    fn fuentes_alone_become_the_tags_fonts_and_the_rest_of_the_rules_stays() {
        let d = lib_work("# mi obra\nobra: {titulo: X}\n\nfuentes:\n  # una nota\n  - rol: dialogue\n    fuente: a/D.ttf\n    uso: Globos\n    notas: angosta\n    alternativa: a/Alt.ttf\n  - rol: shout\n    fuente: a/S.ttf\n  - uso: Carteles\n    fuente: a/Bernard MT Condensed Extra.ttf\n\n# términos\nglosario: []\n", None);
        let t = tags(&d);
        let of = |n: &str| t.iter().find(|x| x.name == n).unwrap_or_else(|| panic!("{n}: {t:?}"));
        assert_eq!((of("TEXTO").font.as_str(), of("TEXTO").usage.as_deref(), of("TEXTO").fallback.as_deref()), ("a/D.ttf", Some("Globos"), Some("a/Alt.ttf")));
        assert_eq!(of("GRITO").font, "a/S.ttf");
        // (what the entry named and today's house font for those it didn't: no page reads differently)
        assert_eq!(of("SFX").font, DEFAULT_TAGS[5].2);
        assert_eq!(of("TITULO").role, "title");
        let extra = of("BERNARD MT CONDENSED");
        assert_eq!((extra.font.as_str(), extra.role.as_str(), extra.usage.as_deref()), ("a/Bernard MT Condensed Extra.ttf", "dialogue", Some("Carteles")));
        assert_eq!(extra.soft_font, None, "an entry that names it wants its font, not TEXTO's");
        assert!(check_tags(&t).is_ok());
        assert_eq!(std::fs::read_to_string(d.join("rules.yaml")).unwrap(), "# mi obra\nobra: {titulo: X}\n\n\n# términos\nglosario: []\n");
        assert!(std::fs::read_to_string(d.join(".capikoma/fuentes-moved.yaml")).unwrap().contains("a/S.ttf"), "the way back");
        // (once: an edit after it isn't undone by the next read)
        let mut e = t.clone();
        e[1].font.clear();
        save_tags(&d, &e).unwrap();
        assert_eq!(tags(&d)[1].font, "");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_work_with_both_keeps_its_tags_looks_and_loses_no_font() {
        let mut mine = vec![default_tag("TEXTO", "dialogue", ""), default_tag("GRITO", "shout", "own/G.ttf"), default_tag("TITULO", "dialogue", "own/T.ttf")];
        mine[1].color = "#ff0000".into();
        let d = lib_work("obra: {titulo: X}\nfuentes:\n  - {rol: dialogue, fuente: a/D.ttf}\n  - {rol: shout, fuente: a/S.ttf}\n", Some(&mine));
        let t = tags(&d);
        let of = |n: &str| t.iter().find(|x| x.name == n).unwrap_or_else(|| panic!("{n}: {t:?}"));
        assert_eq!(of("TEXTO").font, "a/D.ttf", "the tag had none");
        assert_eq!((of("GRITO").font.as_str(), of("GRITO").color.as_str()), ("own/G.ttf", "#ff0000"), "a tag's font wins, as it did");
        assert_eq!(of("TEXTO").soft_font, Some(true), "from `fuentes`: lettering still looks at the raw's form");
        assert_eq!(of("S").font, "a/S.ttf", "and the other font joins as a tag of its own");
        assert_eq!((of("TITULO").font.as_str(), of("TITULO").role.as_str()), ("own/T.ttf", "title"));
        assert_eq!(role_fonts(&t)[1], ("shout", "own/G.ttf".to_string()));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_work_with_neither_writes_nothing_and_gets_the_defaults() {
        let d = lib_work("obra: {titulo: X}\n", None);
        let t = tags(&d);
        assert_eq!(t.iter().map(|x| (x.name.as_str(), x.font.as_str())).collect::<Vec<_>>(), DEFAULT_TAGS.iter().map(|(n, _, f)| (*n, *f)).collect::<Vec<_>>());
        assert!(!tags_path(&d).exists() && old_role_rows(&d).is_empty(), "an older app reads none, as before");
        // (and an empty block just goes)
        let d2 = lib_work("obra: {titulo: X}\nfuentes: []   # nada\nglosario: []\n", None);
        assert!(tags(&d2).len() == DEFAULT_TAGS.len() && !tags_path(&d2).exists());
        assert_eq!(std::fs::read_to_string(d2.join("rules.yaml")).unwrap(), "obra: {titulo: X}\nglosario: []\n");
        let _ = (std::fs::remove_dir_all(&d), std::fs::remove_dir_all(&d2));
    }

    #[test]
    fn the_library_pass_fills_tags_that_had_no_block_once() {
        let root = lib_work("obra: {titulo: raiz}\n", None);
        std::fs::remove_file(root.join("rules.yaml")).unwrap();
        let w = root.join("obra1");
        std::fs::create_dir_all(&w).unwrap();
        std::fs::write(w.join("rules.yaml"), "obra: {titulo: X}\n").unwrap();
        save_tags(&w, &[default_tag("TEXTO", "dialogue", ""), default_tag("GRITO", "shout", "")]).unwrap();
        move_all_fuentes(&root);
        let t = saved_tags(&w).unwrap();
        assert_eq!(t[1].font, DEFAULT_TAGS[1].2, "what it lettered with");
        assert_eq!(t.len(), DEFAULT_TAGS.len());
        let mut e = t.clone();
        e[1].font.clear();
        save_tags(&w, &e).unwrap();
        move_all_fuentes(&root);
        assert_eq!(saved_tags(&w).unwrap()[1].font, "", "the next start leaves it");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_older_apps_save_and_read_are_the_tags() {
        let d = lib_work("obra: {titulo: X}\nfuentes:\n  - {rol: dialogue, fuente: a/D.ttf, uso: globos}\n  - {rol: shout, fuente: a/S.ttf}\n", None);
        let rows = old_role_rows(&d);
        assert_eq!(rows.iter().find(|r| r["rol"] == "dialogue").unwrap()["fuente"], "a/D.ttf");
        assert_eq!(rows.iter().find(|r| r["rol"] == "dialogue").unwrap()["uso"], "globos");
        let row = |r: &str, f: &str| (r.to_string(), f.to_string(), String::new());
        // (saved unchanged: nothing moves)
        let same: Vec<_> = rows.iter().map(|r| row(r["rol"].as_str().unwrap(), r["fuente"].as_str().unwrap())).collect();
        assert!(!take_old_role_rows(&d, &same).unwrap());
        // (a font changed, a role taken out)
        let mut next = same.clone();
        next.retain(|(r, _, _)| r != "shout");
        next.iter_mut().find(|(r, _, _)| r == "note").unwrap().1 = "a/N.ttf".into();
        assert!(take_old_role_rows(&d, &next).unwrap());
        let t = tags(&d);
        assert_eq!(t.iter().find(|x| x.role == "note").unwrap().font, "a/N.ttf");
        assert_eq!(t.iter().find(|x| x.role == "shout").unwrap().font, "", "TEXTO's from here");
        assert_eq!(role_fonts(&t)[1], ("shout", "a/D.ttf".to_string()));
        // (its rules with the block, written late: the fonts go to the tags, the block doesn't stay)
        let (text, changed) = rules_written(&d, "obra: {titulo: X}\nfuentes:\n  - {rol: dialogue, fuente: b/D.ttf}\n").unwrap();
        assert!(changed && !text.contains("fuentes"));
        assert_eq!(tags(&d)[0].font, "b/D.ttf");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_an_older_app_does_not_send_stays_on_save() {
        let mut was = vec![default_tag("TEXTO", "dialogue", "a/D.ttf"), default_tag("GRITO", "shout", "a/S.ttf")];
        was[1].usage = Some("gritos".into());
        was[1].fallback = Some("a/Alt.ttf".into());
        let mut now = vec![default_tag("TEXTO", "dialogue", ""), default_tag("ALARIDO", "shout", "a/S.ttf")];
        kept_on_save(&mut now, &was, Some(("GRITO", "ALARIDO")));
        assert_eq!(now[1].usage.as_deref(), Some("gritos"));
        assert_eq!(now[1].fallback.as_deref(), Some("a/Alt.ttf"));
        assert_eq!(now[0].font, "a/D.ttf", "TEXTO is never left with no font");
        // (a font kept stays soft; one changed, by someone who doesn't know of it, is theirs)
        let was = vec![default_tag("GRITO", "shout", "a/S.ttf")];
        let mut same = vec![Tag { soft_font: None, ..default_tag("GRITO", "shout", "a/S.ttf") }];
        kept_on_save(&mut same, &was, None);
        assert_eq!(same[0].soft_font, Some(true));
        let mut other = vec![Tag { soft_font: None, ..default_tag("GRITO", "shout", "a/O.ttf") }];
        kept_on_save(&mut other, &was, None);
        assert_eq!(other[0].soft_font, None);
    }

    #[test]
    fn a_stored_tag_of_an_old_file_still_reads() {
        let d = lib_work("obra: {titulo: X}\n", None);
        std::fs::create_dir_all(d.join(".capikoma")).unwrap();
        std::fs::write(tags_path(&d), r##"{"tags":[{"name":"TEXTO","role":"dialogue","font":"a.ttf","size":"auto","color":"#000000","stroke":{"color":"#ffffff","width":0.0},"align":"center","case":"como está","italic":false,"bold":false}]}"##).unwrap();
        let t = tags(&d);
        assert_eq!(t[0].usage, None);
        assert!(!serde_json::to_string(&t).unwrap().contains("usage"), "an older app's list has no new keys");
        let _ = std::fs::remove_dir_all(&d);
    }

    // ---- end of one-time

    #[test]
    fn every_work_has_a_sistema_tag() {
        assert!(tags(Path::new("/nonexistent")).iter().any(|t| t.name == "SISTEMA" && t.role == "system" && t.font.ends_with("Roboto-Medium.ttf")));
        // (saved before it was a default: added, named apart from a tag of another role that took its name)
        let d = lib_work("obra: {titulo: X}\n", None);
        std::fs::create_dir_all(d.join(".capikoma")).unwrap();
        std::fs::write(tags_path(&d), r#"{"tags":[{"name":"TEXTO","role":"dialogue","font":"a.ttf"},{"name":"SISTEMA","role":"note","font":"b.ttf"}]}"#).unwrap();
        let t = tags(&d);
        assert_eq!(t.iter().map(|x| (x.name.as_str(), x.role.as_str())).collect::<Vec<_>>(), [("TEXTO", "dialogue"), ("SISTEMA", "note"), ("SISTEMA 2", "system")]);
        assert_eq!(role_fonts(&t).iter().find(|r| r.0 == "system").unwrap().1, "Fuentes CON TILDE/Roboto-Medium.ttf");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn entry_ops_change_only_the_entries_they_name() {
        let names: Vec<String> = ["TEXTO", "GRITO"].iter().map(|s| s.to_string()).collect();
        let text = "# p. 10\nTEXTO: UNO\n\nTEXTO: DOS\n# nota\nsigue\n\nGRITO: ¡TRES!";
        let entries = |t: &str| parse(t, &names).into_iter().filter(|p| !p.note).map(|p| (p.tag, p.text)).collect::<Vec<_>>();
        let e = |id: &str, item: Option<u64>| Entry { id: id.into(), item, ..Default::default() };
        let s = Stored { text: text.into(), entries: vec![e("e1", Some(1)), e("e2", None), e("e3", Some(3))], ..Default::default() };
        let m = with_ops(&s, &[EntryOp::Set { entry: Some(2), item: None, text: Some("#DOS\nya".into()), tag: None }], &names).unwrap();
        assert_eq!(entries(&m.text)[1], ("TEXTO".into(), "#DOS\nya".into()), "{}", m.text);
        assert!(m.text.contains("# nota") && m.text.starts_with("# p. 10"), "comments stay: {}", m.text);
        assert_eq!((m.pins.clone(), m.removed.len()), (vec![Some(1), None, Some(3)], 0));
        let m = with_ops(&s, &[EntryOp::Add { text: "DOS Y MEDIO".into(), tag: None, item: Some(2), after: None }], &names).unwrap();
        assert_eq!(entries(&m.text)[2].1, "DOS Y MEDIO", "before the first pinned past 2: {}", m.text);
        assert_eq!(m.pins, vec![Some(1), None, Some(2), Some(3)]);
        let m = with_ops(&s, &[EntryOp::Add { text: "CERO".into(), tag: Some("grito".into()), item: None, after: Some(0) }, EntryOp::Remove { entry: None, item: Some(3) }], &names).unwrap();
        assert_eq!(entries(&m.text), vec![("GRITO".into(), "CERO".into()), ("TEXTO".into(), "UNO".into()), ("TEXTO".into(), "DOS\nsigue".into())], "{}", m.text);
        assert_eq!((m.pins, m.removed), (vec![None, Some(1), None], vec!["e3".to_string()]));
        assert!(with_ops(&s, &[EntryOp::Remove { entry: None, item: Some(8) }], &names).unwrap_err().contains("item 8"));
        assert!(with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("A\n\nB".into()), tag: None }], &names).is_ok(), "a blank line in the words is one entry still");
        let empty = with_ops(&Stored::default(), &[EntryOp::Add { text: "HOLA".into(), tag: None, item: Some(1), after: None }], &names).unwrap();
        assert_eq!((empty.text.as_str(), empty.pins), ("TEXTO: HOLA", vec![Some(1)]));
        // (a tag at the words' start is the entry's tag, never words on the page)
        let m = with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("TEXTO: ¡TE LO DIJE!".into()), tag: None }], &names).unwrap();
        assert_eq!(entries(&m.text)[0], ("TEXTO".into(), "¡TE LO DIJE!".into()), "{}", m.text);
        let m = with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("grito:  TEXTO: ¡YA!\nSIGUE".into()), tag: None }], &names);
        assert!(m.unwrap_err().contains("two tags"));
        let m = with_ops(&s, &[EntryOp::Add { text: "Grito: ¡AH!".into(), tag: None, item: None, after: None }], &names).unwrap();
        assert_eq!(entries(&m.text)[3], ("GRITO".into(), "¡AH!".into()), "{}", m.text);
        let m = with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("TEXTO: ¡YA!".into()), tag: Some("GRITO".into()) }], &names);
        assert!(m.unwrap_err().contains("`tag` says GRITO"));
        assert_eq!(entries(&with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("HORA: LAS DOS".into()), tag: None }], &names).unwrap().text)[0].1, "HORA: LAS DOS", "a name that's no tag is words");
        assert!(with_ops(&s, &[EntryOp::Set { entry: Some(1), item: None, text: Some("TEXTO:".into()), tag: None }], &names).is_err(), "a tag alone has no words");
        // (what a write leaves out, by id)
        let new = Stored { entries: vec![e("e2", None)], ..Default::default() };
        assert_eq!(left_out(&s, &new), vec![0, 2]);
    }
}
