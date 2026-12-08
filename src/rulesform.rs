//! Reglas as a form (the app's Configuración de la obra, Reglas): a work's rules.yaml read as values and changed by what
//! the form holds, one value at a time (`obra.titulo`, `traduccion`, `estilo.es`, `glosario`...). The file's text
//! stays as it was around what changed: comments, keys the form has no control for, its layout. A change says what
//! the value was when the person started: if someone else changed it meanwhile, it isn't written over (only an
//! agent's terms added at the end of the glossary are taken in, they are what agents do).

use crate::api::{err, ApiError};
use serde_json::{json, Value};
use std::sync::Mutex;

/// One who writes a work's rules.yaml at a time: its text is read, changed and written.
pub static WRITE: Mutex<()> = Mutex::new(());

/// The `obra` values the form has a control for: what the pipeline and the library read.
pub const OBRA_KEYS: &[&str] = &["titulo", "idioma_original", "idiomas", "idioma_base", "negrita", "contorno", "contorno_color", "sentido", "sfx", "sfx_idiomas"];

/// The languages a work is translated into (pipeline/psd/page.py LANGS).
pub const LANGS: &[&str] = &["es", "en", "pt"];

/// A path the form may change: `obra.<one of OBRA_KEYS>`, `traduccion`, `estilo.<lang>`, `glosario`, `voces` (a translator's suggestion accepted).
fn path_ok(path: &str) -> bool {
    match path.split_once('.') {
        Some(("obra", k)) => OBRA_KEYS.contains(&k),
        Some(("estilo", l)) => crate::library::safe_lang(l).is_ok(),
        None => matches!(path, "traduccion" | "glosario" | "voces"),
        _ => false,
    }
}

fn at<'a>(v: &'a Value, path: &str) -> &'a Value {
    path.split('.').fold(v, |v, k| &v[k])
}

fn set_at(v: &mut Value, path: &str, now: Value) {
    let parts: Vec<&str> = path.split('.').collect();
    let mut cur = v;
    for k in &parts[..parts.len() - 1] {
        if !cur.is_object() {
            *cur = json!({});
        }
        cur = cur.as_object_mut().map(|o| o.entry(k.to_string()).or_insert(json!({}))).unwrap_or_else(|| unreachable!());
        if !cur.is_object() {
            *cur = json!({});
        }
    }
    let o = cur.as_object_mut().unwrap_or_else(|| unreachable!());
    let last = parts[parts.len() - 1];
    if now.is_null() {
        o.shift_remove(last);
    } else {
        o.insert(last.to_string(), now);
    }
}

/// A field the form must show its error next to.
#[derive(Debug, PartialEq)]
pub struct Problem {
    pub field: String,
    pub error: String,
}

fn problem(field: impl Into<String>, error: &str) -> Problem {
    Problem { field: field.into(), error: error.into() }
}

fn words(v: &Value) -> Option<&str> {
    v.as_str().map(str::trim).filter(|s| !s.is_empty())
}

fn hex_colour(s: &str) -> bool {
    s.len() == 7 && s.starts_with('#') && s[1..].chars().all(|c| c.is_ascii_hexdigit())
}

/// The values the rules would have, checked as the pipeline reads them: every refusal by its field.
pub fn check(v: &Value) -> Vec<Problem> {
    let mut out = vec![];
    let o = &v["obra"];
    if words(&o["titulo"]).is_none() {
        out.push(problem("obra.titulo", "Escribe el título de la obra."));
    }
    if !o["idioma_original"].is_null() && words(&o["idioma_original"]).is_none_or(|l| crate::library::safe_lang(l).is_err()) {
        out.push(problem("obra.idioma_original", "Elige el idioma del original."));
    }
    let langs: Vec<&str> = o["idiomas"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    if langs.is_empty() || langs.iter().any(|l| !LANGS.contains(l)) {
        out.push(problem("obra.idiomas", "Elige al menos un idioma: español, inglés o portugués."));
    }
    if let Some(b) = words(&o["idioma_base"]) {
        if !langs.is_empty() && !langs.contains(&b) {
            out.push(problem("obra.idioma_base", "El idioma base tiene que ser uno de los idiomas de la obra."));
        }
    } else if !o["idioma_base"].is_null() {
        out.push(problem("obra.idioma_base", "Elige el idioma base."));
    }
    if !(o["negrita"].is_null() || o["negrita"].is_boolean() || o["negrita"] == "auto") {
        out.push(problem("obra.negrita", "Sí, no o automática."));
    }
    if !o["contorno"].is_null() && o["contorno"].as_f64().is_none_or(|w| !(0.0..=20.0).contains(&w)) {
        out.push(problem("obra.contorno", "Un número de 0 a 20 px."));
    }
    if !o["contorno_color"].is_null() && o["contorno_color"].as_str().is_none_or(|c| !hex_colour(c)) {
        out.push(problem("obra.contorno_color", "Un color como #ffffff."));
    }
    if !(o["sentido"].is_null() || o["sentido"] == "rtl" || o["sentido"] == "ltr") {
        out.push(problem("obra.sentido", "De derecha a izquierda o de izquierda a derecha."));
    }
    let sfx_word = |v: &Value| v == "traducir" || v == "nota" || v == "dejar";
    if !(o["sfx"].is_null() || o["sfx"].is_boolean() || sfx_word(&o["sfx"])) {
        out.push(problem("obra.sfx", "Completo, nota o dejar como están."));
    }
    if !(o["sfx_idiomas"].is_null() || o["sfx_idiomas"].as_object().is_some_and(|m| m.values().all(|v| sfx_word(v)))) {
        out.push(problem("obra.sfx_idiomas", "Por idioma: completo, nota o dejar."));
    }
    let lines = |path: String, x: &Value, out: &mut Vec<Problem>| {
        if x.is_null() {
            return;
        }
        let Some(a) = x.as_array() else { return out.push(problem(path, "Una lista de reglas.")) };
        for (i, l) in a.iter().enumerate() {
            if words(l).is_none() {
                out.push(problem(format!("{path}.{i}"), "Una regla no puede quedar vacía."));
            }
        }
    };
    lines("traduccion".into(), &v["traduccion"], &mut out);
    if let Some(e) = v["estilo"].as_object() {
        for (l, x) in e {
            lines(format!("estilo.{l}"), x, &mut out);
        }
    }
    let mut seen: Vec<(String, usize)> = vec![];
    for (i, g) in v["glosario"].as_array().into_iter().flatten().enumerate() {
        match words(&g["original"]) {
            None => out.push(problem(format!("glosario.{i}.original"), "Falta el original.")),
            Some(o) => {
                // (an agent's term is kept by its original: two rows with the same one, only the first is ever read)
                let key = crate::script::norm_tag(o);
                if let Some((_, first)) = seen.iter().find(|(k, _)| *k == key) {
                    out.push(Problem { field: format!("glosario.{i}.original"), error: format!("Ya está en la fila {}.", first + 1) });
                } else {
                    seen.push((key, i));
                }
            }
        }
        let t = &g["traduccion"];
        let some = words(t).is_some() || t.as_object().is_some_and(|m| m.values().any(|x| words(x).is_some()));
        if !some {
            out.push(problem(format!("glosario.{i}.traduccion"), "Falta la traducción."));
        }
    }
    out
}

/// A change the form asks: the value at `path` was `was` when the person started, it becomes `now` (null: gone).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Change {
    pub path: String,
    #[serde(default)]
    pub was: Value,
    #[serde(default)]
    pub now: Value,
}

/// What the form's save gives: the rules' new values, or why not.
#[derive(Debug, PartialEq)]
pub enum Applied {
    Rules(Value),
    /// Someone else changed these meanwhile: (path, its value now).
    Conflicts(Vec<(String, Value)>),
    Problems(Vec<Problem>),
}

fn same_original(a: &Value, b: &Value) -> bool {
    crate::script::norm_tag(a["original"].as_str().unwrap_or_default()) == crate::script::norm_tag(b["original"].as_str().unwrap_or_default())
}

/// The keys of a glossary row in the order a person reads them; a translation's languages as the work's.
fn row_ordered(g: &Value) -> Value {
    let order = ["original", "traduccion", "contexto"];
    let Some(m) = g.as_object() else { return g.clone() };
    let mut out = serde_json::Map::new();
    for k in order.iter().filter(|k| m.contains_key(**k)) {
        out.insert(k.to_string(), m[*k].clone());
    }
    for (k, v) in m.iter().filter(|(k, _)| !order.contains(&k.as_str())) {
        out.insert(k.clone(), v.clone());
    }
    if let Some(t) = out.get_mut("traduccion").and_then(Value::as_object_mut) {
        let mut tm = serde_json::Map::new();
        for l in LANGS.iter().filter(|l| t.contains_key(**l)) {
            tm.insert(l.to_string(), t[*l].clone());
        }
        for (k, v) in t.iter().filter(|(k, _)| !LANGS.contains(&k.as_str())) {
            tm.insert(k.clone(), v.clone());
        }
        *t = tm;
    }
    Value::Object(out)
}

/// `changes` on the rules `cur` (as they are on disk now).
pub fn apply(cur: &Value, changes: &[Change]) -> Applied {
    let mut v = cur.clone();
    let mut conflicts = vec![];
    for c in changes {
        if !path_ok(&c.path) {
            return Applied::Problems(vec![problem(c.path.clone(), "El formulario no cambia ese valor.")]);
        }
        let there = at(cur, &c.path).clone();
        let mut now = c.now.clone();
        if c.path == "glosario" {
            now = Value::Array(now.as_array().into_iter().flatten().map(row_ordered).collect());
        }
        if there == c.was || there == now {
            set_at(&mut v, &c.path, now);
            continue;
        }
        // (the glossary grew meanwhile, as an agent's POST glossary does: its new terms stay after the person's)
        if c.path == "glosario" {
            let (was, there_a) = (c.was.as_array().cloned().unwrap_or_default(), there.as_array().cloned().unwrap_or_default());
            if there_a.len() > was.len() && there_a[..was.len()] == was[..] {
                let mut mine = now.as_array().cloned().unwrap_or_default();
                for g in &there_a[was.len()..] {
                    if !mine.iter().any(|m| same_original(m, g)) {
                        mine.push(g.clone());
                    }
                }
                set_at(&mut v, &c.path, Value::Array(mine));
                continue;
            }
        }
        conflicts.push((c.path.clone(), there));
    }
    if !conflicts.is_empty() {
        return Applied::Conflicts(conflicts);
    }
    // (only what the form changed is checked: an old work's other values are as they were)
    let touched = |f: &str| changes.iter().any(|c| f == c.path || f.starts_with(&format!("{}.", c.path)) || (c.path == "obra.idiomas" && f == "obra.idioma_base"));
    let problems: Vec<Problem> = check(&v).into_iter().filter(|p| touched(&p.field)).collect();
    if !problems.is_empty() {
        return Applied::Problems(problems);
    }
    Applied::Rules(v)
}

// ---- the text: what changed written where it was, the rest as it is

fn indent(l: &str) -> usize {
    l.len() - l.trim_start_matches(' ').len()
}

fn is_note(l: &str) -> bool {
    let t = l.trim();
    t.is_empty() || t.starts_with('#')
}

/// The comment at the end of a key's line (with the spaces before it), outside quotes.
fn line_comment(l: &str) -> &str {
    let (mut sq, mut dq, mut prev_space) = (false, false, false);
    let b = l.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        match c {
            b'\'' if !dq => sq = !sq,
            b'"' if !sq => dq = !dq,
            b'\\' if dq => i += 1,
            b'#' if !sq && !dq && prev_space => {
                let start = l[..i].trim_end().len();
                return &l[start..];
            }
            _ => {}
        }
        prev_space = c == b' ';
        i += 1;
    }
    ""
}

/// A mapping key's line: its key and what follows the colon.
fn key_of(l: &str) -> Option<(String, &str)> {
    let t = l.trim_start();
    if t.starts_with(['-', '#', '{', '[', '?', '&', '*', '!', '|', '>']) {
        return None;
    }
    let mut i = 0;
    let b = t.as_bytes();
    let quote = matches!(b.first(), Some(b'"') | Some(b'\''));
    if quote {
        let q = b[0];
        i = 1;
        while i < b.len() && b[i] != q {
            i += 1;
        }
        i += 1;
    }
    let rest = &t[i.min(t.len())..];
    let colon = rest.find(": ").or_else(|| rest.strip_suffix(':').map(|r| r.len()))?;
    let raw = &t[..i + colon];
    let key = if quote { serde_yaml::from_str::<String>(raw).ok()? } else { raw.trim().to_string() };
    Some((key, t[i + colon + 1..].trim_start()))
}

/// `value` as YAML lines (no newline at the end).
fn yaml_lines(value: &Value) -> Vec<String> {
    serde_yaml::to_string(value).unwrap_or_default().lines().map(str::to_string).collect()
}

/// `key: value` at `ind`, as fresh lines, `comment` kept on its first line.
fn entry_lines(key: &str, value: &Value, ind: usize, comment: &str) -> Vec<String> {
    let mut m = serde_json::Map::new();
    m.insert(key.to_string(), value.clone());
    let pad = " ".repeat(ind);
    // (a list under its key, indented as people write it)
    let more = if value.as_array().is_some_and(|a| !a.is_empty()) { "  " } else { "" };
    let mut out: Vec<String> = yaml_lines(&Value::Object(m)).into_iter().enumerate().map(|(i, l)| if i == 0 { format!("{pad}{l}") } else { format!("{pad}{more}{l}") }).collect();
    if let Some(f) = out.first_mut() {
        f.push_str(comment);
    }
    out
}

/// One item of a list as fresh lines at `ind`.
fn item_lines(value: &Value, ind: usize) -> Vec<String> {
    let pad = " ".repeat(ind);
    yaml_lines(&Value::Array(vec![value.clone()])).into_iter().map(|l| format!("{pad}{l}")).collect()
}

/// A block's pieces: what's before each (comments, blank lines), its lines, and what's left after the last.
struct Piece {
    lead: Vec<String>,
    lines: Vec<String>,
}

/// `lines` cut where a line at `ind` starts a piece (`starts`); deeper lines and the notes before them belong to the
/// piece they're in. None when a line is less indented than `ind`, or one at `ind` doesn't start a piece.
fn pieces(lines: &[String], ind: usize, starts: impl Fn(&str) -> bool, cont: impl Fn(&str) -> bool) -> Option<(Vec<Piece>, Vec<String>)> {
    let mut out: Vec<Piece> = vec![];
    let mut pending: Vec<String> = vec![];
    for l in lines {
        if is_note(l) {
            pending.push(l.clone());
            continue;
        }
        let i = indent(l);
        if i < ind {
            return None;
        }
        if i == ind && starts(l) {
            out.push(Piece { lead: std::mem::take(&mut pending), lines: vec![l.clone()] });
        } else if (i > ind || cont(l)) && !out.is_empty() {
            let p = out.last_mut().unwrap_or_else(|| unreachable!());
            p.lines.append(&mut pending);
            p.lines.push(l.clone());
        } else {
            return None;
        }
    }
    Some((out, pending))
}

/// A mapping's block (its lines at `ind`) with `old` turned into `new`: the keys whose value didn't change as they
/// were, the others rewritten in their place, new keys at its end. None: a block this can't read.
fn patch_map(lines: &[String], ind: usize, old: &Value, new: &Value) -> Option<Vec<String>> {
    let (old_m, new_m) = (old.as_object()?, new.as_object()?);
    let (ps, tail) = pieces(lines, ind, |l| key_of(l).is_some(), |l| l.trim_start().starts_with('-'))?;
    let keys: Vec<String> = ps.iter().map(|p| key_of(&p.lines[0]).map(|k| k.0)).collect::<Option<_>>()?;
    if keys.len() != old_m.len() || keys.iter().any(|k| !old_m.contains_key(k)) {
        return None;
    }
    let mut out = vec![];
    for (p, k) in ps.into_iter().zip(&keys) {
        let Some(nv) = new_m.get(k) else {
            out.extend(p.lead.into_iter().filter(|l| l.trim().is_empty()));
            continue;
        };
        out.extend(p.lead);
        if &old_m[k] == nv {
            out.extend(p.lines);
            continue;
        }
        out.extend(patch_entry(&p.lines, ind, k, &old_m[k], nv));
    }
    for (k, v) in new_m.iter().filter(|(k, _)| !old_m.contains_key(*k)) {
        out.extend(entry_lines(k, v, ind, ""));
    }
    out.extend(tail);
    Some(out)
}

/// A key's lines (its line and the block under it) with its value `old` turned into `new`.
fn patch_entry(lines: &[String], ind: usize, key: &str, old: &Value, new: &Value) -> Vec<String> {
    let head = &lines[0];
    let comment = line_comment(head).to_string();
    let rest = key_of(head).map(|k| k.1.to_string()).unwrap_or_default();
    let block = rest.is_empty() || rest.starts_with('#');
    let body = &lines[1..];
    if block && !body.is_empty() {
        let child = body.iter().find(|l| !is_note(l)).map(|l| indent(l)).unwrap_or(ind + 2);
        let inner = match (old, new) {
            (Value::Object(_), Value::Object(_)) if child > ind => patch_map(body, child, old, new),
            (Value::Array(_), Value::Array(n)) if !n.is_empty() => patch_seq(body, child, old, new),
            _ => None,
        };
        if let Some(inner) = inner {
            let mut out = vec![head.clone()];
            out.extend(inner);
            return out;
        }
    }
    entry_lines(key, new, ind, &comment)
}

/// A list's block (its items at `ind`) with `old` turned into `new`: an item that is still there keeps its lines and
/// the comments above it, wherever it went; an item changed in its place is rewritten there, its comments kept.
fn patch_seq(lines: &[String], ind: usize, old: &Value, new: &Value) -> Option<Vec<String>> {
    let (old_a, new_a) = (old.as_array()?, new.as_array()?);
    let (ps, tail) = pieces(lines, ind, |l| l.trim_start().starts_with('-'), |_| false)?;
    if ps.len() != old_a.len() {
        return None;
    }
    // (the same item: its old lines; the first unused, from where the last one was)
    let mut used = vec![false; old_a.len()];
    let mut from: Vec<Option<usize>> = vec![None; new_a.len()];
    let mut last = 0;
    for (j, nv) in new_a.iter().enumerate() {
        let hit = (last..old_a.len()).chain(0..last).find(|&i| !used[i] && &old_a[i] == nv);
        if let Some(i) = hit {
            used[i] = true;
            from[j] = Some(i);
            last = i + 1;
        }
    }
    let mut ps: Vec<Option<Piece>> = ps.into_iter().map(Some).collect();
    let mut out = vec![];
    for (j, nv) in new_a.iter().enumerate() {
        if let Some(i) = from[j] {
            let p = ps[i].take()?;
            out.extend(p.lead);
            out.extend(p.lines);
            continue;
        }
        // (changed in its place: the item there, if nothing took it, gives its comments and what can stay of its lines)
        if j < old_a.len() && !used[j] {
            used[j] = true;
            let p = ps[j].take()?;
            out.extend(p.lead);
            out.extend(patch_item(&p.lines, ind, &old_a[j], nv));
            continue;
        }
        out.extend(item_lines(nv, ind));
    }
    out.extend(tail);
    Some(out)
}

/// An item's lines (`- ...` at `ind`) with its value `old` turned into `new`: a mapping written as a block keeps its
/// lines that didn't change.
fn patch_item(lines: &[String], ind: usize, old: &Value, new: &Value) -> Vec<String> {
    let first = &lines[0];
    let after = &first[ind + 1..];
    let gap = after.len() - after.trim_start_matches(' ').len();
    if old.is_object() && new.is_object() && gap > 0 && key_of(after.trim_start()).is_some() {
        let child = ind + 1 + gap;
        let mut as_map = vec![format!("{}{}", " ".repeat(child), after.trim_start())];
        as_map.extend(lines[1..].iter().cloned());
        if let Some(mut m) = patch_map(&as_map, child, old, new).filter(|m| m.first().is_some_and(|l| !is_note(l) && indent(l) == child)) {
            m[0] = format!("{}-{}{}", " ".repeat(ind), " ".repeat(gap), &m[0][child..]);
            return m;
        }
    }
    item_lines(new, ind)
}

/// `text` (whose values are `old`) with the values `new`: only what changed is written, the rest stays as it was, its
/// comments too. The text is read back: when it doesn't give `new`, the whole file is written from `new` (the values are
/// never lost, the comments then are).
pub fn patched(text: &str, old: &Value, new: &Value) -> String {
    let lines: Vec<String> = text.lines().map(str::to_string).collect();
    let out = patch_map(&lines, 0, old, new).map(|l| {
        let mut s = l.join("\n");
        s.push('\n');
        s
    });
    let reads = |s: &str| serde_yaml::from_str::<serde_yaml::Value>(s).ok().and_then(|y| serde_json::to_value(y).ok());
    match out {
        Some(s) if reads(&s).as_ref() == Some(new) => s,
        _ => {
            tracing::warn!("rules.yaml: the form's change couldn't keep the file's layout; written whole");
            serde_yaml::to_string(new).unwrap_or_default()
        }
    }
}

/// The rules' text read as values (None: it isn't YAML the form can show).
pub fn values(text: &str) -> Result<Value, String> {
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    let y: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| format!("{e}"))?;
    let v = serde_json::to_value(y).map_err(|e| format!("{e}"))?;
    if v.is_object() { Ok(v) } else { Err("no es un mapa".into()) }
}

/// The answer to a refused save: `{ok: false, problems | conflicts}`.
pub fn refused(a: &Applied) -> Value {
    match a {
        Applied::Problems(p) => json!({"ok": false, "problems": p.iter().map(|p| json!({"field": p.field, "error": p.error})).collect::<Vec<_>>()}),
        Applied::Conflicts(c) => json!({"ok": false, "conflicts": c.iter().map(|(p, v)| json!({"path": p, "now": v})).collect::<Vec<_>>()}),
        Applied::Rules(_) => json!({"ok": true}),
    }
}

/// The text a save from the form writes: (text, values) or the answer that refuses it.
pub fn form_save(text: &str, changes: &[Change]) -> Result<Result<(String, Value), Value>, ApiError> {
    let cur = values(text).map_err(|e| err(axum::http::StatusCode::CONFLICT, format!("rules.yaml no se puede leer: {e}")))?;
    match apply(&cur, changes) {
        Applied::Rules(new) => Ok(Ok((patched(text, &cur, &new), new))),
        a => Ok(Err(refused(&a))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(path: &str, was: Value, now: Value) -> Change {
        Change { path: path.into(), was, now }
    }

    fn save(text: &str, changes: &[Change]) -> String {
        form_save(text, changes).map_err(|e| e.1).unwrap().unwrap().0
    }

    const RULES: &str = "# Reglas de la obra\n\nobra:\n  titulo: \"Mi obra\"   # el de la portada\n  idioma_original: en\n  idiomas: [es]\n  idioma_base: es      # los otros salen de este\n  negrita: auto\n  escala: 2\n  capibara: {es: 1}\n\ntraduccion:\n  # lo primero\n  - Traducir el sentido.\n  - 'No se traducen: SFX.'\n\nestilo:\n  es:\n    - 'risa: JA JA'\n  en: ['laugh: HA HA']\n\nglosario:\n  # nombres\n  - original: GYRO\n    traduccion: GYRO   # igual\n    contexto: nombre\n  - {original: RACE, traduccion: {es: CARRERA, en: RACE}}\n\nvoces: []   # nadie aún\nmio: algo   # de una persona\n";

    #[test]
    fn a_value_changed_keeps_every_other_line() {
        let v = values(RULES).unwrap();
        let out = save(RULES, &[ch("obra.idioma_base", json!("es"), json!("es")), ch("obra.titulo", v["obra"]["titulo"].clone(), json!("Otra: obra"))]);
        assert_eq!(out, RULES.replace("titulo: \"Mi obra\"   # el de la portada", "titulo: 'Otra: obra'   # el de la portada"));
        let out = save(RULES, &[ch("obra.idiomas", json!(["es"]), json!(["es", "en"])), ch("obra.contorno", Value::Null, json!(4))]);
        assert!(out.contains("  idiomas:\n    - es\n    - en\n"), "{out}");
        assert!(out.contains("  capibara: {es: 1}\n  contorno: 4\n\ntraduccion:"), "a new key at the block's end: {out}");
        assert!(out.contains("# el de la portada") && out.contains("mio: algo   # de una persona"));
        let out = save(RULES, &[ch("obra.negrita", json!("auto"), Value::Null)]);
        assert!(!out.contains("negrita") && out.contains("  idioma_base: es      # los otros salen de este\n  escala: 2"));
    }

    #[test]
    fn a_list_keeps_its_items_comments_and_order_by_value() {
        let v = values(RULES).unwrap();
        let mut g = v["glosario"].as_array().unwrap().clone();
        g.swap(0, 1);
        g.push(json!({"original": "JOHNNY", "traduccion": "JOHNNY", "contexto": "nombre: no se traduce"}));
        let out = save(RULES, &[ch("glosario", v["glosario"].clone(), json!(g))]);
        // (a row's comments go with it)
        assert!(out.contains("glosario:\n  - {original: RACE, traduccion: {es: CARRERA, en: RACE}}\n  # nombres\n  - original: GYRO\n    traduccion: GYRO   # igual\n    contexto: nombre\n  - original: JOHNNY\n"), "{out}");
        assert_eq!(values(&out).unwrap()["glosario"], json!(g));
        // (a row edited in its place keeps its comments and lines that didn't change)
        let mut g = v["glosario"].as_array().unwrap().clone();
        g[0]["contexto"] = json!("el italiano");
        let out = save(RULES, &[ch("glosario", v["glosario"].clone(), json!(g))]);
        assert!(out.contains("  # nombres\n  - original: GYRO\n    traduccion: GYRO   # igual\n    contexto: el italiano\n"), "{out}");
        let t = save(RULES, &[ch("traduccion", v["traduccion"].clone(), json!(["Traducir el sentido.", "Nueva regla", "'No se traducen: SFX.'"]))]);
        assert!(t.contains("traduccion:\n  # lo primero\n  - Traducir el sentido.\n"), "{t}");
        assert_eq!(values(&t).unwrap()["traduccion"][2], "'No se traducen: SFX.'");
        let e = save(RULES, &[ch("estilo.en", json!(["laugh: HA HA"]), json!(["laugh: HA HA", "pant: HAH"])), ch("estilo.pt", Value::Null, json!(["risada: HA HA"]))]);
        assert!(e.contains("estilo:\n  es:\n    - 'risa: JA JA'\n  en:\n"), "{e}");
        assert_eq!(values(&e).unwrap()["estilo"]["pt"], json!(["risada: HA HA"]));
    }

    #[test]
    fn empty_lists_and_flow_blocks_become_blocks() {
        let text = "obra: {titulo: X, idiomas: [es]}\nglosario: []   # - {original: ...}\n";
        let out = save(text, &[ch("glosario", json!([]), json!([{"original": "A", "traduccion": "B"}])), ch("obra.negrita", Value::Null, json!(true))]);
        assert_eq!(values(&out).unwrap(), json!({"obra": {"titulo": "X", "idiomas": ["es"], "negrita": true}, "glosario": [{"original": "A", "traduccion": "B"}]}));
        assert!(out.contains("glosario:   # - {original: ...}\n  - original: A\n"), "{out}");
        let back = save(&out, &[ch("glosario", json!([{"original": "A", "traduccion": "B"}]), json!([]))]);
        assert!(back.contains("glosario: []   # - {original: ...}"), "{back}");
    }

    #[test]
    fn someone_elses_change_is_not_written_over_but_an_agents_terms_stay() {
        let v = values(RULES).unwrap();
        let a = apply(&v, &[ch("obra.titulo", json!("Antes"), json!("Mía"))]);
        assert_eq!(a, Applied::Conflicts(vec![("obra.titulo".into(), json!("Mi obra"))]));
        // (the person removed RACE; an agent added KIGURUMI meanwhile)
        let mut grown = v.clone();
        grown["glosario"].as_array_mut().unwrap().push(json!({"original": "KIGURUMI", "traduccion": "DISFRAZ"}));
        let Applied::Rules(n) = apply(&grown, &[ch("glosario", v["glosario"].clone(), json!([v["glosario"][0]]))]) else { panic!() };
        assert_eq!(n["glosario"].as_array().unwrap().iter().map(|g| g["original"].as_str().unwrap()).collect::<Vec<_>>(), ["GYRO", "KIGURUMI"]);
    }

    #[test]
    fn sound_effects_by_language_and_with_notes() {
        let text = "obra: {titulo: X, idiomas: [es, en]}\n";
        let out = save(text, &[ch("obra.sfx", Value::Null, json!("traducir")), ch("obra.sfx_idiomas", Value::Null, json!({"en": "nota"}))]);
        assert_eq!(values(&out).unwrap()["obra"]["sfx_idiomas"], json!({"en": "nota"}), "{out}");
        assert!(check(&json!({"obra": {"titulo": "X", "idiomas": ["es"], "sfx": "nota"}})).is_empty());
        assert!(!check(&json!({"obra": {"titulo": "X", "idiomas": ["es"], "sfx_idiomas": {"es": "otro"}}})).is_empty());
    }

    #[test]
    fn a_bad_value_is_refused_by_its_field() {
        let v = values(RULES).unwrap();
        let mut g = v["glosario"].clone();
        g.as_array_mut().unwrap().push(json!({"original": "gyro", "traduccion": ""}));
        let Applied::Problems(p) = apply(&v, &[ch("glosario", v["glosario"].clone(), g), ch("obra.idioma_base", json!("es"), json!("pt")), ch("obra.contorno", Value::Null, json!(40))]) else { panic!() };
        let f: Vec<&str> = p.iter().map(|p| p.field.as_str()).collect();
        assert_eq!(f, ["obra.idioma_base", "obra.contorno", "glosario.2.original", "glosario.2.traduccion"]);
        assert_eq!(p[2].error, "Ya está en la fila 1.");
        assert!(matches!(apply(&v, &[ch("typeo", Value::Null, json!([]))]), Applied::Problems(_)), "not the form's");
        // (voices: a translator's suggestion the owner accepts goes in by the form)
        assert!(matches!(apply(&v, &[ch("voces", v["voces"].clone(), json!([{"personaje": "Agni", "trato": "usted con Doma"}]))]), Applied::Rules(_)));
        // (an old work's value the form didn't touch isn't held against it)
        let old = json!({"obra": {"titulo": "X", "idiomas": ["es", "fr"]}});
        assert!(matches!(apply(&old, &[ch("obra.titulo", json!("X"), json!("Y"))]), Applied::Rules(_)));
    }

    #[test]
    fn the_seed_rules_round_trip_through_every_section() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/testdata/rules-sbr.yaml")).unwrap();
        let v = values(&text).unwrap();
        let mut g = v["glosario"].as_array().unwrap().clone();
        g[1]["traduccion"]["pt"] = json!("CORRIDA!");
        g.remove(2);
        let changes = [
            ch("glosario", v["glosario"].clone(), json!(g)),
            ch("obra.titulo", v["obra"]["titulo"].clone(), json!("SBR")),
            ch("traduccion", v["traduccion"].clone(), json!(v["traduccion"].as_array().unwrap()[1..])),
            ch("estilo.es", v["estilo"]["es"].clone(), json!(["risa: JA"])),
        ];
        let out = save(&text, &changes);
        let n = values(&out).unwrap();
        assert_eq!(n["glosario"], json!(g));
        assert_eq!(n["estilo"]["en"], v["estilo"]["en"]);
        let kept = text.lines().filter(|l| l.trim_start().starts_with('#')).filter(|l| !out.contains(*l)).count();
        assert_eq!(kept, 0, "every comment line stays");
    }
}
