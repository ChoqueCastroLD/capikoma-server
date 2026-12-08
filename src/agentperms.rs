//! What an agent's token may do: the permissions a person gives it (Configuración, API para agentes), and the one table
//! of what each call of the agent API needs (each route says its `Need` where agentapi.rs mounts it; here, what each
//! action inside a route needs: a tool, an edit op, a live op, a measure, a `do=`). Refused by default: an action not in
//! these tables is not run, so a new one can't slip past (tests walk the routes, the tools of agent.py and flow.py, the
//! edit ops and the op kinds).
//!
//! The words are the person's (Spanish): the agent quotes them when it asks for a permission.
//!
//! Two permissions a person might expect aren't here because the agent API has no call for them: approving a page, and
//! making chapters or pages.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Perm {
    Read,
    Texts,
    Clean,
    Comment,
    Upscale,
    Spend,
    Capishot,
    Delete,
    Publish,
}

use Perm::*;

/// Every permission, in the order the sheet shows them.
pub const ALL: [Perm; 9] = [Read, Texts, Clean, Comment, Upscale, Spend, Capishot, Delete, Publish];
/// What an agent needs to clean and letter a page: the default.
pub const LETRISTA: [Perm; 4] = [Read, Texts, Clean, Comment];
pub const READ_ONLY: [Perm; 1] = [Read];

impl Perm {
    pub fn id(self) -> &'static str {
        match self {
            Read => "read",
            Texts => "texts",
            Clean => "clean",
            Comment => "comment",
            Upscale => "upscale",
            Spend => "spend",
            Capishot => "capishot",
            Delete => "delete",
            Publish => "publish",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Read => "Leer",
            Texts => "Escribir textos y guion",
            Clean => "Limpiar",
            Comment => "Comentar",
            Upscale => "Escalar con IA",
            Spend => "Gastar créditos",
            Capishot => "Comandos de Capishot",
            Delete => "Borrar",
            Publish => "Subir a Capibara",
        }
    }

    pub fn says(self) -> &'static str {
        match self {
            Read => "Ver las páginas, sus capas, el guion, los comentarios y las reglas de la obra.",
            Texts => "Letrear, traducir y corregir textos, escribir el guion y cambiar las etiquetas de la obra. Basta para tipear una página sin limpiarla.",
            Clean => "Quitar las letras de la raw, hacer máscaras y mandarlas a Manga LaMa.",
            Comment => "Escribir y cerrar comentarios, y descartar falsas alarmas de la revisión.",
            Upscale => "Pedir que una PC con GPU escale la página: cambia su tamaño.",
            Spend => "Usar la IA de pago de Capikoma: cada llamada descuenta créditos.",
            Capishot => "Cualquier cambio en cualquier capa de la página, con los comandos del editor.",
            Delete => "Quitar de la página textos y limpiezas ya hechos.",
            Publish => "Subir capítulos a Capibara Traductor y publicarlos, como tú desde la app (necesitas poder subir en el scan).",
        }
    }
}

/// The sheet's words, from here so the app never disagrees with what the server enforces. `paid`: the server has
/// Capikoma's paid AI on (off: Gastar créditos means nothing, and isn't offered).
pub fn catalog(paid: bool) -> Value {
    let shown: Vec<Value> = ALL.iter().filter(|p| paid || **p != Spend).map(|p| json!({"id": p.id(), "name": p.name(), "says": p.says(), "always": *p == Read})).collect();
    let preset = |id: &str, name: &str, l: &[Perm]| json!({"id": id, "name": name, "perms": l.iter().map(|p| p.id()).collect::<Vec<_>>()});
    json!({"perms": shown, "presets": [preset("letrista", "Letrista", &LETRISTA), preset("lectura", "Solo lectura", &READ_ONLY), preset("todo", "Todo", &ALL)]})
}

/// What a set of permissions is called: its preset, or its names.
pub fn words(perms: &[Perm]) -> String {
    let has = |l: &[Perm]| l.len() == perms.len() && l.iter().all(|p| perms.contains(p));
    if has(&LETRISTA) {
        return "Letrista".into();
    }
    if has(&READ_ONLY) {
        return "Solo lectura".into();
    }
    if has(&ALL) {
        return "Todo".into();
    }
    ALL.iter().filter(|p| perms.contains(p)).map(|p| p.name()).collect::<Vec<_>>().join(", ")
}

/// What a route needs (the table is `agentapi::routes`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Need {
    /// Nothing, no token (the skills, what answers an unknown address).
    Open,
    /// The guide: no token needed; with `&do=` it's `Do`, with a token it also shows the page.
    Guide,
    /// One permission.
    Has(Perm),
    /// Depends on what the call asks: `actions` says.
    Do,
    Tools,
    /// A tool on a chapter's pages: what that tool needs on one.
    ChapterTools,
    /// `{"pages":{"p005":[{name,input},…],…}}`: what each page's calls need, as on a page.
    ChapterFixes,
    Measure,
    Edit,
    Ops,
    Capishot,
}

/// An edit op of `POST edit` (the only ones it takes) and what it needs. `revert` by the group it brings back.
pub const EDIT_OPS: [(&str, &[Perm]); 19] = [
    ("text", &[Texts]),
    ("add_text", &[Texts]),
    ("visible", &[Texts]),
    ("rename", &[Texts]),
    ("fade", &[Texts]),
    ("outline", &[Texts]),
    ("fit", &[Texts]),
    ("recenter", &[Texts]),
    ("revert", &[Texts, Clean]),
    ("clean", &[Clean]),
    ("erase", &[Clean]),
    ("bubble_clean", &[Clean]),
    ("clean_fragment", &[Clean]),
    ("reclean", &[Clean]),
    ("ai_remove", &[Clean]),
    ("delete", &[Delete]),
    ("check", &[Spend]),
    ("ai_review", &[Spend]),
    ("highlights", &[Spend]),
];

/// The tools `POST chapter/tools` runs on every page.
pub const CHAPTER_TOOLS: [&str; 4] = ["page_auto", "type_auto", "clean_items", "review"];

/// A tool of `POST tools` (agent.py TOOLS and flow.py FLOW_TOOLS) and what it needs.
pub fn tool(name: &str) -> Option<&'static [Perm]> {
    Some(match name {
        "look" | "list_texts" | "list_cleans" | "match_font" | "find_balloon" | "find_fonts" | "erase_preview" | "compare" | "langs_sheet" | "review" | "find_text" => &[Read],
        "type_auto" | "tag_from_text" | "edit_text" | "add_text" | "fade" | "center_on_original" | "center_in_balloon" | "clip_to_panel" | "translate_text" | "copy_texts" | "replicate" | "reletter" | "fit" | "polish" | "fix_all" | "letter_items" | "occlude" | "text_perspective" | "text_shape" | "text_style" => &[Texts],
        "clean_zone" | "bubble_clean" | "erase" | "ai_mask" | "ai_remove" | "masks_decide" | "redo_clean" | "clean_items" | "clean_selection" => &[Clean],
        "page_auto" => &[Clean, Texts],
        // (what this token made is its own to take back; anyone else's asks for Borrar, said by the pipeline: agent.py, `may_delete`)
        "delete_text" => &[Texts],
        "remove_clean" => &[Clean],
        "undo" => &[Clean, Texts],
        "resolve" => &[Comment],
        _ => return None,
    })
}

/// A live op: by its kind and the layer's group; a layer that is neither a text nor a clean (the base, a group of the
/// person's) only with Capishot, which changes any layer.
fn live_op(op: &Value) -> Result<Vec<Perm>, String> {
    let group = op["layer"].as_str().unwrap_or("").split('/').next().unwrap_or("");
    let by_group = if group.starts_with("lang") { Texts } else if group == "clean" { Clean } else { Capishot };
    match op["kind"].as_str().unwrap_or("") {
        "script" | "text" | "style" | "masks" => Ok(vec![Texts]),
        "delete" => Ok(vec![Delete]),
        "create" | "props" | "order" | "mask" | "pixels" => Ok(vec![by_group]),
        o => Err(format!("no live op of kind «{o}» (they are {})", crate::liveops::KINDS.join(", "))),
    }
}

/// A Capishot command deletes layers: Capishot alone doesn't let it past Borrar.
fn command_deletes(id: &str) -> bool {
    id.starts_with("layer.delete")
}

/// What a call needs on top of `actions`: at least one of these. Making a page's PSD changes nothing on it, and both typing
/// and cleaning start there.
pub fn any_of(need: Need, q: &HashMap<String, String>) -> &'static [Perm] {
    match need {
        Need::Guide | Need::Do if q.get("do").is_some_and(|d| d == "init") => &[Texts, Clean],
        _ => &[],
    }
}

/// What a call needs, by what it asks. An action in none of the tables: refused, saying so.
pub fn actions(need: Need, q: &HashMap<String, String>, body: &Value) -> Result<Vec<Perm>, String> {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let mut out = match need {
        Need::Open | Need::Guide if !q.get("do").is_some_and(|d| !d.is_empty()) => vec![],
        Need::Open => vec![],
        Need::Has(p) => vec![p],
        Need::Guide | Need::Do => match q.get("do").map(String::as_str).unwrap_or("") {
            // (either of them: any_of)
            "init" => vec![],
            "clean" if q.get("n").is_some_and(|n| !n.is_empty()) => vec![Clean],
            "clean" => vec![Clean, Spend],
            "find" | "check" => vec![Spend],
            "texts" | "translate" => vec![Texts, Spend],
            "fix" => vec![Texts, Clean, Spend],
            "upscale" | "cancel_upscale" => vec![Upscale],
            // (nothing to run: the handler answers what exists)
            _ => vec![Read],
        },
        Need::Tools => {
            let mut v = vec![];
            for c in list(&body["calls"]) {
                let name = c["name"].as_str().unwrap_or("");
                // (a measure sent here is answered by the handler with the right call)
                if crate::agentapi::MEASURE.contains(&name) && name != "review" {
                    continue;
                }
                // (taking back a text needs what writing one does, and a clean what cleaning does; with neither named, both go back)
                if name == "undo" {
                    match c["input"]["what"].as_str() {
                        Some("texts") => v.push(Texts),
                        Some("clean") => v.push(Clean),
                        _ => v.extend_from_slice(&[Clean, Texts]),
                    }
                    continue;
                }
                v.extend_from_slice(tool(name).ok_or_else(|| format!("no tool «{name}» (GET tools lists them)"))?);
                // (the type's own false alarm: a token that only types can answer it)
                if name == "review" && c["input"].get("dismiss").is_some() {
                    v.push(Texts);
                }
            }
            v
        }
        Need::ChapterFixes => {
            let mut v = vec![];
            for calls in body["pages"].as_object().into_iter().flat_map(|m| m.values()) {
                v.extend(actions(Need::Tools, q, &serde_json::json!({"calls": calls}))?);
            }
            v
        }
        Need::ChapterTools => {
            let name = body["tool"].as_str().unwrap_or("");
            if !CHAPTER_TOOLS.contains(&name) {
                return Err(format!("`tool` is one of {}: a fix is a page's own call", CHAPTER_TOOLS.join(", ")));
            }
            tool(name).unwrap_or(&[]).to_vec()
        }
        Need::Measure => match body["name"].as_str().unwrap_or("") {
            "ai_mask" => vec![Clean],
            "detect" if ["reject", "unreject"].iter().any(|k| body["args"][k].as_array().is_some_and(|a| !a.is_empty())) => vec![Clean],
            "review" if body["args"].get("dismiss").is_some() => vec![Texts],
            _ => vec![Read],
        },
        Need::Edit => {
            let mut v = vec![];
            for o in list(&body["ops"]) {
                let name = o["op"].as_str().unwrap_or("");
                match name {
                    "revert" => v.push(if o["group"] == "clean" { Clean } else { Texts }),
                    // (not an op it takes: the handler refuses it saying which are)
                    _ => v.extend_from_slice(EDIT_OPS.iter().find(|(n, _)| *n == name).map_or(&[Read][..], |(_, p)| p)),
                }
            }
            v
        }
        Need::Ops => {
            let mut v = vec![];
            for o in list(&body["ops"]) {
                v.extend(live_op(&o)?);
            }
            v
        }
        Need::Capishot => {
            let mut v = vec![Capishot];
            if list(&body["commands"]).iter().any(|c| command_deletes(c["command"].as_str().unwrap_or(""))) {
                v.push(Delete);
            }
            v
        }
    };
    out.sort();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    fn tools(calls: Value) -> Vec<Perm> {
        actions(Need::Tools, &q(&[]), &json!({ "calls": calls })).unwrap()
    }

    #[test]
    fn every_tool_of_the_pipeline_says_what_it_needs() {
        // (read from agent.py and flow.py: a tool added there without a line here fails this, and is refused meanwhile)
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("pipeline/psd");
        let mut seen = 0;
        for (file, start) in [("agent.py", "TOOLS = ["), ("flow.py", "FLOW_TOOLS = [")] {
            let text = std::fs::read_to_string(root.join(file)).unwrap();
            let at = text.find(&format!("\n{start}")).unwrap_or_else(|| panic!("{file}: {start}"));
            let body = &text[at..];
            let end = body.find("\n]").unwrap();
            for chunk in body[..end].split("{'name': '").skip(1) {
                let name = &chunk[..chunk.find('\'').unwrap()];
                assert!(tool(name).is_some(), "{file}: the tool {name} has no permission in agentperms::tool");
                seen += 1;
            }
        }
        assert!(seen > 25, "the tools were read: {seen}");
    }

    #[test]
    fn every_edit_op_and_live_kind_says_what_it_needs() {
        for k in crate::liveops::KINDS {
            assert!(live_op(&json!({"kind": k, "layer": "lang_es/fragment_1_1"})).is_ok(), "{k}");
        }
        assert!(live_op(&json!({"kind": "explode", "layer": "lang_es/x"})).is_err(), "an unknown kind is refused");
        assert_eq!(actions(Need::Edit, &q(&[]), &json!({"ops": [{"op": "text"}, {"op": "delete"}]})).unwrap(), vec![Texts, Delete]);
        assert_eq!(actions(Need::Edit, &q(&[]), &json!({"ops": [{"op": "revert", "group": "clean", "n": 3}]})).unwrap(), vec![Clean]);
        assert_eq!(actions(Need::Edit, &q(&[]), &json!({"ops": [{"op": "revert", "group": "lang_es"}]})).unwrap(), vec![Texts]);
        assert_eq!(actions(Need::Edit, &q(&[]), &json!({"ops": [{"op": "check"}]})).unwrap(), vec![Spend]);
    }

    #[test]
    fn each_action_needs_its_permission() {
        assert_eq!(tools(json!([{"name": "letter_items"}])), vec![Texts]);
        assert_eq!(tools(json!([{"name": "text_perspective"}, {"name": "text_shape"}, {"name": "text_style"}])), vec![Texts]);
        assert_eq!(tools(json!([{"name": "clean_items"}])), vec![Clean]);
        assert_eq!(tools(json!([{"name": "page_auto"}])), vec![Texts, Clean]);
        assert_eq!(tools(json!([{"name": "undo", "input": {"what": "texts", "n": 3}}])), vec![Texts]);
        assert_eq!(tools(json!([{"name": "undo", "input": {"what": "clean"}}])), vec![Clean]);
        assert_eq!(tools(json!([{"name": "undo"}])), vec![Texts, Clean]);
        assert_eq!(tools(json!([{"name": "type_auto"}])), vec![Texts], "only the type needs only Texts");
        assert_eq!(tools(json!([{"name": "remove_clean"}, {"name": "edit_text"}])), vec![Texts, Clean], "all of what a call asks");
        assert_eq!(tools(json!([{"name": "delete_text"}])), vec![Texts], "its own: anyone else's asks for Borrar in the pipeline");
        assert_eq!(tools(json!([{"name": "review"}])), vec![Read]);
        assert_eq!(tools(json!([{"name": "review", "input": {"dismiss": []}}])), vec![Read, Texts]);
        assert!(actions(Need::Tools, &q(&[]), &json!({"calls": [{"name": "nuke_page"}]})).unwrap_err().contains("nuke_page"), "not in the table: refused");
        // (a chapter's tool needs what it needs on a page, and only those run there)
        let chapter = |t: &str| actions(Need::ChapterTools, &q(&[]), &json!({"tool": t}));
        assert_eq!(chapter("type_auto").unwrap(), vec![Texts]);
        assert_eq!(chapter("clean_items").unwrap(), vec![Clean]);
        assert_eq!(chapter("page_auto").unwrap(), vec![Texts, Clean]);
        assert_eq!(chapter("review").unwrap(), vec![Read]);
        assert!(chapter("edit_text").unwrap_err().contains("a page's own call"));
        // (a chapter's fixes need what their calls need on a page)
        let fixes = |b: Value| actions(Need::ChapterFixes, &q(&[]), &b);
        assert_eq!(fixes(json!({"pages": {"p001": [{"name": "edit_text"}], "p002": [{"name": "review"}]}})).unwrap(), vec![Read, Texts]);
        assert!(fixes(json!({"pages": {"p001": [{"name": "nuke_page"}]}})).unwrap_err().contains("nuke_page"));
        let m = |b: Value| actions(Need::Measure, &q(&[]), &b).unwrap();
        assert_eq!(m(json!({"name": "detect"})), vec![Read]);
        assert_eq!(m(json!({"name": "detect", "args": {"reject": [3]}})), vec![Clean]);
        assert_eq!(m(json!({"name": "ai_mask", "args": {"n": 1}})), vec![Clean]);
        assert_eq!(m(json!({"name": "review", "args": {"dismiss": [{"n": 1}]}})), vec![Texts]);
        let d = |p: &[(&str, &str)]| actions(Need::Do, &q(p), &Value::Null).unwrap();
        assert_eq!(d(&[("do", "init")]), Vec::<Perm>::new());
        assert_eq!(any_of(Need::Do, &q(&[("do", "init")])), &[Texts, Clean]);
        assert!(any_of(Need::Do, &q(&[("do", "clean")])).is_empty());
        assert_eq!(d(&[("do", "clean"), ("n", "3")]), vec![Clean]);
        assert_eq!(d(&[("do", "clean")]), vec![Clean, Spend]);
        assert_eq!(d(&[("do", "translate")]), vec![Texts, Spend]);
        assert_eq!(d(&[("do", "upscale"), ("scale", "2")]), vec![Upscale]);
        assert_eq!(d(&[("do", "cancel_upscale")]), vec![Upscale]);
        assert_eq!(actions(Need::Guide, &q(&[]), &Value::Null).unwrap(), vec![], "the guide alone needs nothing");
        assert_eq!(actions(Need::Guide, &q(&[("do", "upscale")]), &Value::Null).unwrap(), vec![Upscale], "the guide's &do= is an action");
        let o = |k: &str, l: &str| live_op(&json!({"kind": k, "layer": l})).unwrap();
        assert_eq!((o("text", "lang_es/a"), o("pixels", "clean/a"), o("pixels", "base/a"), o("delete", "clean/a")), (vec![Texts], vec![Clean], vec![Capishot], vec![Delete]));
        let c = |id: &str| actions(Need::Capishot, &q(&[]), &json!({"commands": [{"command": id}]})).unwrap();
        assert_eq!((c("type.setStyle"), c("layer.delete")), (vec![Capishot], vec![Capishot, Delete]));
    }

    #[test]
    fn a_preset_is_said_by_its_name_and_spending_is_only_offered_with_paid_ai() {
        assert_eq!(words(&[Clean, Comment, Read, Texts]), "Letrista");
        assert_eq!(words(&[Read]), "Solo lectura");
        assert_eq!(words(&ALL), "Todo");
        assert_eq!(words(&[Read, Delete]), "Leer, Borrar");
        let names = |v: &Value| v["perms"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert!(names(&catalog(true)).contains(&"spend".to_string()) && !names(&catalog(false)).contains(&"spend".to_string()));
        assert_eq!(catalog(true)["presets"][0]["id"], "letrista", "the default comes first");
        assert!(!LETRISTA.contains(&Spend) && !LETRISTA.contains(&Delete), "off by default");
    }
}
