//! The glossary's review before a chapter is translated: what the translator's brief proposes (its terms, each with a
//! translation per language) laid against the work's glossary as it is, a row per term: those it would change, those it
//! adds, those that stay; then the table the person approved written back into the glossary, by the rules form
//! (rulesform.rs, the same checks as Reglas). Pure: values in, values out.

use crate::script::norm_tag;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Where a row of the review stands.
pub const CHANGED: &str = "changed";
pub const NEW: &str = "new";
pub const SAME: &str = "same";

/// Two translations that read the same on a page: the case and the spaces aside (manga is lettered in capitals).
fn same_words(a: &str, b: &str) -> bool {
    let n = |s: &str| s.to_uppercase().split_whitespace().collect::<Vec<_>>().join(" ");
    n(a) == n(b)
}

fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.trim().to_string(),
        Value::Null => String::new(),
        o => o.to_string(),
    }
}

/// A glossary row's translation per language: an object as it says, one text the base language's.
pub fn translations(row: &Value, base: &str) -> BTreeMap<String, String> {
    match &row["traduccion"] {
        Value::Object(m) => m.iter().map(|(k, v)| (k.clone(), text(v))).filter(|(_, v)| !v.is_empty()).collect(),
        Value::Null => BTreeMap::new(),
        v => [(base.to_string(), text(v))].into_iter().filter(|(_, v)| !v.is_empty()).collect(),
    }
}

/// The rows of the review: each proposed term against the glossary (`glosario`, the rules' list), then each glossary row
/// the brief didn't name, unchanged. `langs`: the run's languages, `base`: the work's. `seen`: where an original first
/// shows in the chapter, (its order, its page). -> [{original, kind, current: {lang}, proposed: {lang}, context, page?,
/// order}], those seen in the chapter first, in the chapter's order.
pub fn rows(glosario: &Value, proposed: &[Value], langs: &[String], base: &str, seen: impl Fn(&str) -> Option<(usize, String)>) -> Vec<Value> {
    let current: Vec<&Value> = glosario.as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let mut out = vec![];
    let mut named: Vec<String> = vec![];
    for t in proposed {
        let original = text(&t["original"]);
        let key = norm_tag(&original);
        if original.is_empty() || named.contains(&key) {
            continue;
        }
        named.push(key.clone());
        let had = current.iter().find(|g| norm_tag(&text(&g["original"])) == key);
        let now = had.map(|g| translations(g, base)).unwrap_or_default();
        let mut said: BTreeMap<String, String> = BTreeMap::new();
        for l in langs {
            let p = text(&t["translation"][l.as_str()]);
            let c = now.get(l).cloned().unwrap_or_default();
            // (the glossary's own words where the proposal reads the same: no difference to show)
            said.insert(l.clone(), if p.is_empty() || (!c.is_empty() && same_words(&p, &c)) { c } else { p });
        }
        let changes = langs.iter().any(|l| !said[l].is_empty() && Some(&said[l]) != now.get(l));
        let kind = match had {
            None => NEW,
            Some(_) if changes => CHANGED,
            Some(_) => SAME,
        };
        let shown = had.map(|g| text(&g["original"])).unwrap_or(original);
        let context = if kind == SAME { had.map(|g| text(&g["contexto"])).unwrap_or_default() } else { text(&t["context"]) };
        out.push(row(&shown, kind, &now, &said, &context, langs, seen(&shown)));
    }
    for g in &current {
        let original = text(&g["original"]);
        if original.is_empty() || named.contains(&norm_tag(&original)) {
            continue;
        }
        let now = translations(g, base);
        out.push(row(&original, SAME, &now, &now, &text(&g["contexto"]), langs, seen(&original)));
    }
    let far = out.len() + 100_000;
    let mut keyed: Vec<(usize, usize, Value)> = out.into_iter().enumerate().map(|(i, r)| (r["order"].as_u64().map_or(far + i, |o| o as usize), i, r)).collect();
    keyed.sort_by_key(|(o, i, _)| (*o, *i));
    keyed.into_iter().map(|(_, _, r)| r).collect()
}

fn row(original: &str, kind: &str, now: &BTreeMap<String, String>, said: &BTreeMap<String, String>, context: &str, langs: &[String], at: Option<(usize, String)>) -> Value {
    let pick = |m: &BTreeMap<String, String>| -> Map<String, Value> { langs.iter().map(|l| (l.clone(), json!(m.get(l).cloned().unwrap_or_default()))).collect() };
    let mut r = json!({"original": original, "kind": kind, "current": pick(now), "proposed": pick(said), "context": context});
    if let Some((order, page)) = at {
        r["order"] = json!(order);
        r["page"] = json!(page);
    }
    r
}

/// Where each original first shows in the chapter's words (`pages`: each page's OCR text, in order): (the order of
/// that place, its page).
pub fn first_seen(pages: &[(String, String)]) -> impl Fn(&str) -> Option<(usize, String)> + '_ {
    move |original: &str| {
        let want = norm_tag(original);
        if want.is_empty() {
            return None;
        }
        let mut at = 0;
        for (pg, words) in pages {
            let hay = norm_tag(words);
            if let Some(i) = hay.find(&want) {
                return Some((at + i, pg.clone()));
            }
            at += hay.len() + 1;
        }
        None
    }
}

/// A row of the table the person approved.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct Reviewed {
    pub original: String,
    /// The glossary row it was (its original as the review showed it); none: a term added.
    pub from: Option<String>,
    /// Its translation per language (an empty one: none of its own).
    pub traduccion: BTreeMap<String, String>,
    pub contexto: Option<String>,
}

/// The approved table written into the glossary as it is now (`glosario`): each row the review showed (`shown`, their
/// originals) and the person kept changed in its place, keeping what else it had (other languages, other keys); those
/// they removed gone; those added at the end. A row someone added meanwhile, that the review never showed, stays.
/// -> (the new list, for each of its rows the table's row it came from).
pub fn apply(glosario: &Value, shown: &[String], table: &[Reviewed], langs: &[String], base: &str) -> (Value, Vec<Option<usize>>) {
    let shown: Vec<String> = shown.iter().map(|s| norm_tag(s)).collect();
    let mut used = vec![false; table.len()];
    let mut out = vec![];
    let mut from = vec![];
    let find = |key: &str, used: &[bool]| table.iter().enumerate().position(|(i, r)| !used[i] && r.from.as_deref().map(norm_tag).as_deref() == Some(key));
    for g in glosario.as_array().into_iter().flatten() {
        let key = norm_tag(&text(&g["original"]));
        match find(&key, &used) {
            Some(i) => {
                used[i] = true;
                out.push(edited(g, &table[i], langs, base));
                from.push(Some(i));
            }
            // (removed in the review; kept when the review never showed it)
            None if shown.contains(&key) => {}
            None => {
                out.push(g.clone());
                from.push(None);
            }
        }
    }
    for (i, r) in table.iter().enumerate().filter(|(i, _)| !used[*i]) {
        out.push(edited(&json!({}), r, langs, base));
        from.push(Some(i));
    }
    (Value::Array(out), from)
}

/// A glossary row with the table's words on it: its original, its translation in each language of the run (one text
/// when it was one text and only the base language has words), its context; what else it had kept.
fn edited(g: &Value, r: &Reviewed, langs: &[String], base: &str) -> Value {
    let mut m = g.as_object().cloned().unwrap_or_default();
    m.insert("original".into(), json!(r.original.trim()));
    let mut tr: Map<String, Value> = match &g["traduccion"] {
        Value::Object(o) => o.clone(),
        Value::Null => Map::new(),
        v => [(base.to_string(), json!(text(v)))].into_iter().collect(),
    };
    for l in langs {
        match r.traduccion.get(l).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(w) => {
                tr.insert(l.clone(), json!(w));
            }
            None => {
                tr.shift_remove(l);
            }
        }
    }
    let was_one = !g["traduccion"].is_object();
    let one = tr.len() <= 1 && tr.keys().all(|k| k == base) && (was_one || langs.len() == 1);
    m.insert("traduccion".into(), if one { tr.get(base).cloned().unwrap_or(json!("")) } else { Value::Object(tr) });
    match r.contexto.as_deref().map(str::trim) {
        Some("") => {
            m.shift_remove("contexto");
        }
        Some(c) => {
            m.insert("contexto".into(), json!(c));
        }
        None => {}
    }
    Value::Object(m)
}

/// A refusal of the rules form on the new glossary, said by the table's rows: [{row, field (`original`, `traduccion`), error}].
pub fn problems_by_row(refused: &Value, from: &[Option<usize>]) -> Vec<Value> {
    refused["problems"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| {
            let f = p["field"].as_str()?;
            let mut parts = f.split('.');
            (parts.next()? == "glosario").then_some(())?;
            let i: usize = parts.next()?.parse().ok()?;
            let field = parts.next().unwrap_or("original");
            Some(json!({"row": from.get(i).copied().flatten(), "field": field, "error": p["error"]}))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn langs(l: &[&str]) -> Vec<String> {
        l.iter().map(|s| s.to_string()).collect()
    }

    fn kinds(r: &[Value]) -> Vec<(String, String)> {
        r.iter().map(|r| (r["original"].as_str().unwrap().to_string(), r["kind"].as_str().unwrap().to_string())).collect()
    }

    #[test]
    fn the_owners_example_changed_new_and_unchanged() {
        let g = json!([{"original": "Mr. Simpson", "traduccion": "Señor Simpson"}, {"original": "SPRINGFIELD", "traduccion": "SPRINGFIELD", "contexto": "la ciudad"},
                       {"original": "Moe", "traduccion": "Moe"}]);
        let p = vec![
            json!({"original": "MR. SIMPSON", "translation": {"es": "Sr. Simpson"}, "context": "en la carta lo abrevian"}),
            json!({"original": "Mr. Burns", "translation": {"es": "Sr. Burns"}, "context": "el jefe, hombre"}),
            json!({"original": "Springfield", "translation": {"es": "springfield"}, "context": "otra cosa"}),
            json!({"original": "mr. burns", "translation": {"es": "otro"}, "context": ""}),
        ];
        let pages = vec![("p001".to_string(), "MR. BURNS: SIMPSON! SPRINGFIELD".to_string()), ("p002".to_string(), "MR. SIMPSON, MOE".to_string())];
        let r = rows(&g, &p, &langs(&["es"]), "es", first_seen(&pages));
        assert_eq!(kinds(&r), [("Mr. Burns".into(), NEW.into()), ("SPRINGFIELD".into(), SAME.into()), ("Mr. Simpson".into(), CHANGED.into()), ("Moe".into(), SAME.into())]);
        let simpson = &r[2];
        assert_eq!(simpson["current"]["es"], "Señor Simpson");
        assert_eq!(simpson["proposed"]["es"], "Sr. Simpson");
        assert_eq!(simpson["context"], "en la carta lo abrevian");
        assert_eq!(simpson["page"], "p002");
        assert_eq!(r[0]["current"]["es"], "", "a new term has no current");
        // (a proposal that only changes the case keeps the glossary's words, and its context)
        assert_eq!(r[1]["proposed"]["es"], "SPRINGFIELD");
        assert_eq!(r[1]["context"], "la ciudad");
    }

    #[test]
    fn per_language_a_term_changed_in_one_language_only() {
        let g = json!([{"original": "RACE", "traduccion": {"es": "CARRERA", "en": "RACE", "fr": "COURSE"}}, {"original": "GYRO", "traduccion": "GYRO"}]);
        let p = vec![
            json!({"original": "RACE", "translation": {"es": "CARRERA", "pt": "CORRIDA"}, "context": "falta en portugués"}),
            json!({"original": "GYRO", "translation": {"es": "GYRO", "pt": "GYRO"}, "context": ""}),
        ];
        let r = rows(&g, &p, &langs(&["es", "pt"]), "es", |_| None);
        assert_eq!(kinds(&r), [("RACE".into(), CHANGED.into()), ("GYRO".into(), CHANGED.into())]);
        assert_eq!(r[0]["current"], json!({"es": "CARRERA", "pt": ""}));
        assert_eq!(r[0]["proposed"], json!({"es": "CARRERA", "pt": "CORRIDA"}));
        let r = rows(&g, &p, &langs(&["es"]), "es", |_| None);
        assert_eq!(kinds(&r), [("RACE".into(), SAME.into()), ("GYRO".into(), SAME.into())], "only the run's languages count");
    }

    #[test]
    fn the_approved_table_on_the_glossary_as_it_is_now() {
        let now = json!([
            {"original": "Mr. Simpson", "traduccion": "Señor Simpson", "nota": "de una persona"},
            {"original": "RACE", "traduccion": {"es": "CARRERA", "en": "RACE"}, "contexto": "la del desierto"},
            {"original": "MOE", "traduccion": "MOE"},
            {"original": "KIGURUMI", "traduccion": "DISFRAZ"},
        ]);
        let shown = langs(&["Mr. Simpson", "RACE", "MOE"]);
        let table = vec![
            Reviewed { original: "Mr. Burns".into(), traduccion: [("es".into(), "Sr. Burns".into())].into(), contexto: Some("el jefe".into()), ..Default::default() },
            Reviewed { original: "Mr. Simpson".into(), from: Some("Mr. Simpson".into()), traduccion: [("es".into(), "Sr. Simpson".into())].into(), contexto: None },
            Reviewed { original: "RACE".into(), from: Some("race".into()), traduccion: [("es".into(), "LA CARRERA".into())].into(), contexto: Some(String::new()) },
        ];
        let (g, from) = apply(&now, &shown, &table, &langs(&["es"]), "es");
        assert_eq!(
            g,
            json!([
                {"original": "Mr. Simpson", "traduccion": "Sr. Simpson", "nota": "de una persona"},
                {"original": "RACE", "traduccion": {"es": "LA CARRERA", "en": "RACE"}},
                {"original": "KIGURUMI", "traduccion": "DISFRAZ"},
                {"original": "Mr. Burns", "traduccion": "Sr. Burns", "contexto": "el jefe"},
            ]),
            "MOE removed, KIGURUMI (added meanwhile, never shown) kept, Mr. Burns at the end"
        );
        assert_eq!(from, vec![Some(1), Some(2), None, Some(0)]);
        // (nothing changed: the glossary as it was)
        let same: Vec<Reviewed> = [("Mr. Simpson", "Señor Simpson"), ("MOE", "MOE")]
            .iter()
            .map(|(o, t)| Reviewed { original: o.to_string(), from: Some(o.to_string()), traduccion: [("es".into(), t.to_string())].into(), contexto: None })
            .collect();
        let (g2, _) = apply(&now, &langs(&["Mr. Simpson", "MOE"]), &same, &langs(&["es"]), "es");
        assert_eq!(g2[0], now[0]);
        assert_eq!(g2[2], now[2]);
        // (several languages: an object)
        let t = vec![Reviewed { original: "LUNA".into(), traduccion: [("es".into(), "LUNA".into()), ("pt".into(), "LUA".into())].into(), ..Default::default() }];
        let (g3, _) = apply(&json!([]), &[], &t, &langs(&["es", "pt"]), "es");
        assert_eq!(g3, json!([{"original": "LUNA", "traduccion": {"es": "LUNA", "pt": "LUA"}}]));
    }

    #[test]
    fn the_rules_forms_refusals_said_by_row() {
        let now = json!([{"original": "MOE", "traduccion": "MOE"}]);
        let table = vec![
            Reviewed { original: "moe".into(), traduccion: [("es".into(), "MOE".into())].into(), ..Default::default() },
            Reviewed { original: " ".into(), traduccion: [("es".into(), "X".into())].into(), ..Default::default() },
        ];
        let (g, from) = apply(&now, &[], &table, &langs(&["es"]), "es");
        let v = json!({"obra": {"titulo": "T", "idiomas": ["es"]}, "glosario": now});
        let crate::rulesform::Applied::Problems(p) = crate::rulesform::apply(&v, &[crate::rulesform::Change { path: "glosario".into(), was: v["glosario"].clone(), now: g }]) else { panic!() };
        let said = problems_by_row(&crate::rulesform::refused(&crate::rulesform::Applied::Problems(p)), &from);
        assert_eq!(said, vec![json!({"row": 0, "field": "original", "error": "Ya está en la fila 1."}), json!({"row": 1, "field": "original", "error": "Falta el original."})]);
    }
}
