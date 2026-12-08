//! A work's own settings (the Proyecto window): which paid features it may use, its tags and its pages' guion (the
//! translation the typesetter letters from, script.rs), the font library (upload, remove, tags) and who is working on it
//! (the PCs' workers, the outside agents).

use crate::api::{err, Access, Admin, ApiError, Who};
use crate::library::{self, Page};
use crate::script;
use crate::store::{now_ms, write_atomic};
use crate::App;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type S = State<Arc<App>>;
type R<T = Json<Value>> = Result<T, ApiError>;

/// The biggest font file and script taken.
const FONT_MAX: usize = 25 << 20;
const SCRIPT_MAX: usize = 2 << 20;

fn yes() -> bool {
    true
}

/// `<work>/.capikoma/settings.json`: what a work may use. Everything is on until someone turns it off.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Settings {
    /// The AI calls paid with credits (reading, translating, reviews, the correcting agent).
    #[serde(default = "yes")]
    pub paid_ai: bool,
    /// Claude's final look at each typed page (a comment per problem), after the automatic flow: off unless the work
    /// turns it on (US$0.009 a page; cheap first, the owner 2026-11-18).
    #[serde(default)]
    pub final_check: bool,
    /// A vision AI's second look at the sound effects drawn in pieces or on a slant, each moved, turned and sized to
    /// the raw's (the owner's choice, 2026-11-18: optional, it costs a call a page with such sounds).
    #[serde(default)]
    pub sfx_ai: bool,
    /// Agents (Capikoma's own and outside ones through the agent API) working on its pages.
    #[serde(default = "yes")]
    pub agents: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { paid_ai: true, final_check: false, sfx_ai: false, agents: true }
    }
}

fn settings_path(root: &Path, project: &str) -> PathBuf {
    root.join(project).join(".capikoma").join("settings.json")
}

pub fn settings(root: &Path, project: &str) -> Settings {
    std::fs::read(settings_path(root, project)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Refused when the work has its paid AI turned off (Proyecto, Ajustes).
pub fn paid_ok(app: &App, project: &str) -> Result<(), ApiError> {
    if project.is_empty() || settings(&app.cfg.root, project).paid_ai {
        return Ok(());
    }
    Err(err(StatusCode::FORBIDDEN, "la IA de pago está apagada en esta obra (Proyecto, Ajustes)"))
}

/// Refused when the work has its agents turned off.
pub fn agents_ok(app: &App, project: &str) -> Result<(), ApiError> {
    if project.is_empty() || settings(&app.cfg.root, project).agents {
        return Ok(());
    }
    Err(err(StatusCode::FORBIDDEN, "los agentes están apagados en esta obra (Proyecto, Ajustes)"))
}

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/api/project/settings", get(settings_get).put(settings_put))
        .route("/api/project/escala", axum::routing::put(escala_put))
        .route("/api/project/escalado", axum::routing::put(escalado_put))
        .route("/api/project/upscale", axum::routing::put(upscale_put))
        .route("/api/project/tags", get(tags_get).put(tags_put))
        .route("/api/project/tags/use", get(tags_use))
        .route("/api/page/script", get(page_script_get).put(page_script_put).layer(axum::extract::DefaultBodyLimit::max(SCRIPT_MAX + 4096)))
        .route("/api/page/script/place", axum::routing::post(page_script_place))
        .route("/api/fonts/library", get(library_get).delete(font_delete))
        .route("/api/fonts/upload", axum::routing::post(font_upload).layer(axum::extract::DefaultBodyLimit::max(FONT_MAX)))
        .route("/api/fonts/scan", axum::routing::post(scan_font_upload).layer(axum::extract::DefaultBodyLimit::max(FONT_MAX)))
        .route("/api/fonts/tags", axum::routing::put(font_tags_put))
        .route("/api/fonts/sha", get(fonts_sha))
        .route("/api/agents/live", get(agents_live))
}

#[derive(Deserialize)]
struct P {
    #[serde(default)]
    p: String,
}

async fn settings_get(State(app): S, Query(q): Query<P>) -> R {
    library::project(&app.cfg, &q.p)?;
    Ok(Json(settings_json(&app.cfg.root, &q.p)))
}

/// A work's Ajustes as the app reads them: what it may use and its escalado.
fn settings_json(root: &Path, p: &str) -> Value {
    let mut v = json!(settings(root, p));
    let d = upscale_defaults(root, p).unwrap_or_default();
    v["escalado"] = json!({"of": d.escalado, "scale": d.scale_or_2(), "model": d.model});
    // (an app before 3.48 reads Al subir páginas here: what the raw's escalado was)
    v["escala"] = json!(if d.escalado == Escalado::Raw { d.scale_or_2() } else { 1 });
    v
}

/// A work's escalado: what is upscaled on its pages, decided with the work (Nueva obra, Configuración de la obra, Ajustes) so that
/// nobody working on it has to guess. Every upscale, a person's or an agent's, passes `upscale_refused`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Escalado {
    /// Nothing is upscaled: every page stays at its raw's size.
    #[default]
    No,
    /// The raw, before cleaning (Base); the pages that arrive are queued for it.
    Raw,
    /// The clean page, after cleaning (Limpieza).
    Clean,
}

/// Where it's changed, in the words a person reads.
const WHO_CHANGES: &str = "Se cambia en Configuración de la obra, Ajustes.";

/// Why this work refuses an upscale of the raw (or of the clean page, `clean`) at `scale` (0: the work's), in a person's
/// words; None: it's what the work does.
pub fn upscale_refused(root: &Path, project: &str, clean: bool, scale: u64) -> Option<String> {
    let d = upscale_defaults(root, project).unwrap_or_default();
    let why = match (d.escalado, clean) {
        (Escalado::No, _) => "Esta obra no se escala: las páginas se quedan al tamaño de la raw.".to_string(),
        (Escalado::Raw, true) => "En esta obra se escala la raw, antes de limpiar (en Base), no la limpia.".to_string(),
        (Escalado::Clean, false) => "En esta obra se escala la limpia, después de limpiar (en Limpieza), no la raw.".to_string(),
        _ if scale > 1 && scale != d.scale_or_2() => format!("En esta obra se escala a {}x.", d.scale_or_2()),
        _ => return None,
    };
    Some(format!("{why} {WHO_CHANGES}"))
}

/// The work's escalado in one line for an agent: what it does about upscales without asking anyone.
pub fn escalado_for_agents(root: &Path, project: &str) -> String {
    let d = upscale_defaults(root, project).unwrap_or_default();
    let x = d.scale_or_2();
    let said = match d.escalado {
        Escalado::No => "this work is never upscaled (its owner decided): every page stays at its raw's size; never upscale it".to_string(),
        Escalado::Raw => format!("this work upscales the raw x{x} before cleaning (its owner decided; new pages are queued for it on their own); `do=upscale&scale={x}` only when your person tells you"),
        Escalado::Clean => format!("this work upscales the clean page x{x} after cleaning (its owner decided); `do=upscale&from=clean&scale={x}` only when your person tells you, once the page is clean"),
    };
    format!("**Upscale**: {said}. Don't ask your person about it: it changes in the app (Configuración de la obra, Ajustes).")
}

#[derive(Deserialize)]
struct Escala {
    escala: u64,
}

/// An app before 3.48's Al subir páginas: 1 is no se escala, 2 or 4 the raw at that scale (what it was).
async fn escala_put(State(app): S, Query(q): Query<P>, Json(b): Json<Escala>) -> R {
    if ![1, 2, 4].contains(&b.escala) {
        return Err(err(StatusCode::BAD_REQUEST, "escala: 1, 2 o 4"));
    }
    let d = upscale_defaults(&app.cfg.root, &q.p).unwrap_or_default();
    let (escalado, scale) = if b.escala == 1 { (Escalado::No, d.scale_or_2()) } else { (Escalado::Raw, b.escala) };
    set_escalado(&app, &q.p, &EscaladoBody { escalado, scale, model: None })?;
    Ok(Json(json!({"ok": true, "escala": b.escala})))
}

#[derive(Deserialize)]
pub struct EscaladoBody {
    pub escalado: Escalado,
    #[serde(default)]
    pub scale: u64,
    /// The model it's made with (`""`: by the page); None keeps the one it has.
    #[serde(default)]
    pub model: Option<String>,
}

/// The work's escalado. Nothing already on its pages changes: a page upscaled before keeps what it has.
async fn escalado_put(State(app): S, Query(q): Query<P>, Json(b): Json<EscaladoBody>) -> R {
    let d = set_escalado(&app, &q.p, &b)?;
    Ok(Json(json!({"ok": true, "escalado": {"of": d.escalado, "scale": d.scale_or_2(), "model": d.model}})))
}

fn set_escalado(app: &App, project: &str, b: &EscaladoBody) -> Result<UpscaleDefaults, ApiError> {
    library::project(&app.cfg, project)?;
    let mut d = upscale_defaults(&app.cfg.root, project).unwrap_or_default();
    if b.escalado != Escalado::No || b.scale != 0 {
        if ![2, 4].contains(&b.scale) {
            return Err(err(StatusCode::BAD_REQUEST, "scale: 2 o 4"));
        }
        d.scale = b.scale;
    }
    d.escalado = b.escalado;
    if let Some(m) = &b.model {
        d.model = if m == "auto" { String::new() } else { m.clone() };
    }
    write_upscale_defaults(&app.cfg.root, project, &d)?;
    Ok(d)
}

/// What Escalar con IA starts with on a work's pages (Guardar como predeterminado de la obra), and the work's escalado: one
/// file, one scale.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UpscaleDefaults {
    #[serde(default)]
    pub scale: u64,
    #[serde(default)]
    pub escalado: Escalado,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub content: String,
    #[serde(flatten)]
    pub opts: crate::gpu::UpOpts,
}

impl UpscaleDefaults {
    pub fn scale_or_2(&self) -> u64 {
        if self.scale == 4 { 4 } else { 2 }
    }
}

fn upscale_path(root: &Path, project: &str) -> PathBuf {
    root.join(project).join(".capikoma").join("upscale.json")
}

pub fn upscale_defaults(root: &Path, project: &str) -> Option<UpscaleDefaults> {
    std::fs::read(upscale_path(root, project)).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

pub fn write_upscale_defaults(root: &Path, project: &str, d: &UpscaleDefaults) -> Result<(), ApiError> {
    let path = upscale_path(root, project);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(anyhow::Error::from)?;
    }
    write_atomic(&path, &serde_json::to_vec_pretty(d).map_err(anyhow::Error::from)?)?;
    Ok(())
}

/// Guardar como predeterminado de la obra: the options Escalar con IA starts with. The work's escalado stays as its owner
/// set it, its scale too unless the work is upscaled.
async fn upscale_put(State(app): S, Query(q): Query<P>, Json(mut b): Json<UpscaleDefaults>) -> R {
    library::project(&app.cfg, &q.p)?;
    if ![2, 4].contains(&b.scale) {
        return Err(err(StatusCode::BAD_REQUEST, "scale: 2 o 4"));
    }
    b.opts.check().map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    b.escalado = upscale_defaults(&app.cfg.root, &q.p).unwrap_or_default().escalado;
    write_upscale_defaults(&app.cfg.root, &q.p, &b)?;
    Ok(Json(json!(b)))
}

/// One-time (remove after 2026-11-21): Al subir páginas lived in rules.yaml's `obra.escala`; a work with 2 or 4 there
/// upscales the raw at that scale now. The line goes from rules.yaml, so it runs once.
pub fn move_old_escala(root: &Path, project: &str) {
    let dir = root.join(project);
    let Some(old) = library::rules_obra(&dir).get("escala").map(|v| v.as_u64().unwrap_or(1)) else { return };
    let mut d = upscale_defaults(root, project).unwrap_or_default();
    if old == 2 || old == 4 {
        d.escalado = Escalado::Raw;
        d.scale = old;
        if let Err(e) = write_upscale_defaults(root, project, &d) {
            tracing::warn!("one-time: {project}'s escala {old}: {}", e.1);
            return;
        }
    }
    match library::drop_rules_escala(&dir) {
        Ok(()) => tracing::info!("one-time: {project}'s escala {old} is its escalado now"),
        Err(e) => tracing::warn!("one-time: {project}'s escala {old} stays in rules.yaml: {e:#}"),
    }
}

/// Owners only: what a work may spend is theirs to decide.
async fn settings_put(State(app): S, Query(q): Query<P>, Json(s): Json<Settings>) -> R {
    library::project(&app.cfg, &q.p)?;
    let path = settings_path(&app.cfg.root, &q.p);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(anyhow::Error::from)?;
    }
    write_atomic(&path, &serde_json::to_vec_pretty(&s).map_err(anyhow::Error::from)?)?;
    Ok(Json(settings_json(&app.cfg.root, &q.p)))
}

// ---- the guion (script.rs): a work's tags, a page's guion per language, placing an entry

#[derive(Deserialize)]
pub struct ScriptQ {
    #[serde(default)]
    pub lang: String,
}

/// The language asked, else the work's base one.
pub fn lang_of(app: &App, project: &str, lang: &str) -> Result<String, ApiError> {
    let l = if lang.is_empty() { library::project(&app.cfg, project)?.base_lang } else { lang.to_string() };
    library::safe_lang(&l).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(l)
}

pub fn tags_answer(app: &App, project: &str) -> R {
    library::project(&app.cfg, project)?;
    Ok(Json(json!({"tags": script::tags(&app.cfg.root.join(project)), "roles": script::ROLES})))
}

#[derive(Deserialize)]
pub struct TagsBody {
    tags: Vec<script::Tag>,
    #[serde(default)]
    rename: Option<Rename>,
    /// What changed in each tag, for the texts placed with it on the work's pages.
    #[serde(default)]
    follow: Vec<Follow>,
    /// The page whose texts the caller changed itself (`chapter/page`).
    #[serde(default)]
    follow_except: Option<String>,
    /// Its language there (its other languages' texts follow from here).
    #[serde(default)]
    follow_except_lang: Option<String>,
}

/// A tag's change on its texts: `style` as a `style` op's data (colour, font, size, outline...), with `from` what the tag
/// said: only a text's part that still says that takes it (what differs is that text's own).
#[derive(Deserialize, Clone)]
struct Follow {
    tag: String,
    style: Value,
}

#[derive(Deserialize)]
struct Rename {
    from: String,
    to: String,
}

/// The work's tags replaced (the whole list); `rename`: a tag's new name written in every guion of the work.
/// What an older app doesn't know of a tag stays, and TEXTO is never left with no font: every other tag falls back on it.
pub fn tags_write(app: &App, project: &str, mut b: TagsBody, by: &str) -> R {
    library::project(&app.cfg, project)?;
    script::check_tags(&b.tags).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let work = app.cfg.root.join(project);
    let was = script::tags(&work);
    // (a tag's `look` is only what its caller sends: a list sent back to change a font leaves the raw's colours to the raw)
    script::kept_on_save(&mut b.tags, &was, b.rename.as_ref().map(|r| (r.from.as_str(), r.to.as_str())));
    script::save_tags(&work, &b.tags)?;
    let renamed = b.rename.filter(|r| !r.from.trim().is_empty() && !r.to.trim().is_empty()).map(|r| script::rename_everywhere(&work, &r.from, &r.to)).unwrap_or(0);
    tell_tags(app, project, by);
    let mut out = json!({"tags": b.tags, "roles": script::ROLES, "renamed_pages": renamed});
    let now = looks_now(&was, &b.tags);
    if !now.is_empty() {
        out["look_now"] = json!(now);
        out["said"] = json!(format!(
            "{} now a saved look: its colour, outline and effects win over the raw's in lettering and review. Send \"look\": false in it to take the raw's again.",
            now.iter().map(|n| format!("{n} is")).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(Json(out))
}

/// The tags whose saved look starts winning over the raw's with this write.
fn looks_now(was: &[script::Tag], now: &[script::Tag]) -> Vec<String> {
    now.iter()
        .filter(|t| t.look == Some(true) && !was.iter().any(|o| script::norm_tag(&o.name) == script::norm_tag(&t.name) && o.look == Some(true)))
        .map(|t| t.name.clone())
        .collect()
}

/// Everyone on the work reads its tags again.
pub fn tell_tags(app: &App, project: &str, by: &str) {
    let _ = app.events.send(crate::Event::Tags { project: project.to_string(), by: by.to_string() });
}

fn tag_names(app: &App, project: &str) -> Vec<String> {
    script::tags(&app.cfg.root.join(project)).into_iter().map(|t| t.name).collect()
}

pub fn script_answer(app: &App, page: &Page, lang: &str) -> R {
    let lang = lang_of(app, &page.project, lang)?;
    // (a page whose links were lost takes back the texts with its entries' very words)
    let healed = script::heal(page, &lang, &app.queue.live).unwrap_or(false);
    let v = script::view(page, &lang, &script::load(page, &lang), &tag_names(app, &page.project), &app.queue.live);
    if healed {
        let by = v["by"].as_str().unwrap_or("").to_string();
        announce_script(app, page, &lang, &v, &by, None);
    }
    Ok(Json(v))
}

/// How a guion's write looks, said when one comes in another shape (a Fire Punch tester's first PUT failed on the field's name).
pub const SCRIPT_EXAMPLE: &str = "a guion's write is {\"text\": \"the whole guion as one string, an entry per paragraph (a blank line between entries), TAG: before its words when it has one, \\\"3| \\\" before it to pin it to item 3, **bold** and *italic* around words the raw sets apart\", \"pins\"?: [item n or null, one per entry in order]}; e.g. {\"text\":\"HOLA, *VERDADERA* NENETO.\\n\\nGRITO: ¡**NO**!\",\"pins\":[1,2]}";

#[derive(Deserialize, Default)]
pub struct ScriptBody {
    /// The guion's text (none only with `undo`).
    #[serde(default)]
    pub text: Option<String>,
    /// Each entry's pin in `text`'s order (notes aside): the item it is for, null for none. Not said: each entry keeps its own.
    #[serde(default)]
    pub pins: Option<Vec<Option<u64>>>,
    #[serde(default)]
    pub base_version: Option<u64>,
    #[serde(default)]
    pub placed: serde_json::Map<String, Value>,
    /// Links by hand (Enlazar): each entry by its place in `text`, `layer` null to unlink.
    #[serde(default)]
    pub link: Vec<script::Link>,
    /// Deshacer of the write that made this version (its answer's `relinked.undo`).
    #[serde(default)]
    pub undo: Option<u64>,
    /// A tag's change in `text` comes from a chip or its Ctrl+Z: the caller gave the text its look, what differs included.
    #[serde(default)]
    pub keep_look: bool,
    /// Only say what this text would give (its rooms, `checks`, `entries`; an agent's call `too_long` too): nothing written, nobody told.
    #[serde(default)]
    pub dry: bool,
    /// An agent's text replaces the whole guion, the entries it leaves out removed (without it, a write that would remove
    /// any is refused): the guion before is kept with the page's versions and Deshacer takes it back.
    #[serde(default)]
    pub replace: bool,
    /// The ids of the entries this write removes on purpose (an agent's `remove` op).
    #[serde(skip)]
    pub removes: Vec<String>,
}

/// The page's guion written (PUT, or a live `script` op): kept, told to every tab on the page (announce_script), and the layers that follow their entries given their new words. -> the guion now, with
/// `notice` when it overwrote another author's version, `relinked` when texts took words by a guess, and what stayed apart: `unplaced` (the entries with no text) and `without_entry` (the texts with no entry).
pub fn script_write(app: &App, page: &Page, lang: &str, mut b: ScriptBody, by: &str) -> R {
    let lang = lang_of(app, &page.project, lang)?;
    // (an entry pinned in the text, `3| TEXTO: …`: its pin, the words without it)
    if b.pins.is_none() {
        if let Some((text, pins)) = b.text.as_deref().and_then(script::pins_in_text) {
            b.text = Some(text);
            b.pins = Some(pins);
        }
    }
    if let (Some(text), Some(pins)) = (&b.text, &b.pins) {
        let n = script::entry_count(text, &tag_names(app, &page.project));
        if pins.len() != n {
            return Err(err(StatusCode::BAD_REQUEST, format!("`pins` says {} entries and the text has {n}: one per entry, in order, null for an entry with no pin", pins.len())));
        }
    }
    // (an agent's text never takes away entries it didn't name: refused, unless it says it replaces the whole guion)
    let mut replaced: Option<(script::Stored, Vec<usize>)> = None;
    if by.starts_with("agente:") && b.undo.is_none() {
        if let Some(text) = b.text.as_deref() {
            let old = script::load(page, &lang);
            let fonts = app.cfg.fonts_dir.clone();
            let family = |f: &str| library::safe_rel(f).ok().and_then(|_| script::font_family(&fonts.join(f)));
            let ask = script::Asked { text, pins: b.pins.as_deref(), base: b.base_version, placed: Some(&b.placed), link: &b.link, keep_look: b.keep_look, way_back: false };
            let w = script::dry_write(page, &lang, &ask, by, &app.queue.live, &family);
            let gone: Vec<usize> = script::left_out(&old, &w.stored).into_iter().filter(|k| !b.removes.contains(&old.entries[*k].id)).collect();
            if !gone.is_empty() && !b.replace && !b.dry {
                return Err(err(StatusCode::CONFLICT, refused_removal(&old, &gone)));
            }
            if !gone.is_empty() {
                replaced = Some((old, gone));
            }
        }
    }
    if b.dry {
        let Some(text) = b.text.as_deref() else { return Err(err(StatusCode::BAD_REQUEST, "a `dry` write says its text")) };
        let fonts = app.cfg.fonts_dir.clone();
        let family = |f: &str| library::safe_rel(f).ok().and_then(|_| script::font_family(&fonts.join(f)));
        let ask = script::Asked { text, pins: b.pins.as_deref(), base: b.base_version, placed: Some(&b.placed), link: &b.link, keep_look: b.keep_look, way_back: false };
        let w = script::dry_write(page, &lang, &ask, by, &app.queue.live, &family);
        let mut v = script::view(page, &lang, &w.stored, &tag_names(app, &page.project), &app.queue.live);
        v["dry"] = json!("DRY RUN, NOTHING SAVED: the same call without `dry` writes it");
        v["saved"] = json!(false);
        if let Some((old, gone)) = &replaced {
            v["would_remove"] = json!(gone.iter().map(|k| entry_said(old, *k)).collect::<Vec<_>>());
        }
        return Ok(Json(v));
    }
    let kept = match &replaced {
        Some((old, _)) => Some(script::keep_version(page, &lang, old, by).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?),
        None => None,
    };
    let w = match (b.undo, &b.text) {
        (Some(version), _) => script::undo(page, &lang, version, by)?.map_err(|_| err(StatusCode::CONFLICT, "El guion cambió después: ya no se puede deshacer."))?,
        (None, Some(text)) => {
            if text.len() > SCRIPT_MAX {
                return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "el guion de una página es de 2 MB como mucho"));
            }
            let fonts = app.cfg.fonts_dir.clone();
            let family = |f: &str| library::safe_rel(f).ok().and_then(|_| script::font_family(&fonts.join(f)));
            let ask = script::Asked { text, pins: b.pins.as_deref(), base: b.base_version, placed: Some(&b.placed), link: &b.link, keep_look: b.keep_look, way_back: replaced.is_some() };
            script::write(page, &lang, &ask, by, &app.queue.live, &family)?
        }
        (None, None) => return Err(err(StatusCode::BAD_REQUEST, SCRIPT_EXAMPLE)),
    };
    let mut v = script::view(page, &lang, &w.stored, &tag_names(app, &page.project), &app.queue.live);
    announce_script(app, page, &lang, &v, by, w.notice.as_ref());
    let key = page.key();
    if !w.follow.is_empty() && page.psd().exists() {
        if let Err(e) = app.queue.post_ops(page, &w.follow, by) {
            tracing::warn!("guion {key}: the layers' words: {e}");
        }
    }
    if let Some(n) = w.notice {
        v["notice"] = n;
    }
    v["followed"] = json!(w.follow.iter().filter(|o| o["kind"] == "text").map(|o| o["layer"].clone()).collect::<Vec<_>>());
    if let Some(g) = w.guessed.as_ref().filter(|g| g.step != "replace" || g.texts > 0) {
        tracing::info!("guion {key} {lang}: {} texts relinked by {}", g.texts, g.step);
        v["relinked"] = json!({"texts": g.texts, "step": g.step, "undo": g.undo});
    }
    v["unplaced"] = json!(v["entries"].as_array().into_iter().flatten().filter(|e| e["layer"].is_null()).map(|e| e["id"].clone()).collect::<Vec<_>>());
    if let (Some((old, gone)), Some(id)) = (&replaced, kept) {
        tracing::info!("guion {key} {lang}: replaced whole by {by}, {} entries removed, kept as {id}", gone.len());
        v["replaced"] = json!({"removed": gone.iter().map(|k| entry_said(old, *k)).collect::<Vec<_>>(), "undo": w.stored.version, "version": id,
            "said": format!("you replaced the whole guion and removed {} entries: the one before is kept with the page's versions; PUT script {{\"undo\": {}}} takes it back while nobody writes after you", gone.len(), w.stored.version)});
    }
    Ok(Json(v))
}

/// An entry of a guion as a refusal or a replace says it: its number (1 the first), tag, words, pin, who wrote the guion.
fn entry_said(s: &script::Stored, k: usize) -> Value {
    let e = &s.entries[k];
    let words: String = e.text.replace('\n', " ").chars().take(60).collect();
    json!({"entry": k + 1, "tag": e.tag, "text": words, "item": e.item})
}

/// Why an agent's write was refused: the entries it would remove, and what to send instead.
fn refused_removal(old: &script::Stored, gone: &[usize]) -> String {
    let said: Vec<String> = gone.iter().take(12).map(|k| {
        let e = &old.entries[*k];
        let words: String = e.text.replace('\n', " ").chars().take(40).collect();
        format!("{} {}: «{words}»{}", k + 1, e.tag, e.item.map(|n| format!(" (pinned to item {n})")).unwrap_or_default())
    }).collect();
    let whose = if old.by.is_empty() || old.by.starts_with("agente:") || old.by == "ai" { String::new() } else { format!(" The guion is {}'s, a person's.", old.by) };
    format!("refused: this text would remove {} of the guion's {} entries ({}{}).{whose} Nothing was written. Change entries one by one: POST script/entries {{\"ops\":[{{\"op\":\"set\",\"entry\":3,\"text\":\"…\"}},{{\"op\":\"add\",\"item\":7,\"text\":\"…\"}},{{\"op\":\"remove\",\"entry\":5}}]}} (in chapter/script, a page's {{\"ops\":[…]}}); or send the whole guion again with every entry in it; only to replace it all on purpose, \"replace\": true.",
        gone.len(), old.entries.len(), said.join("; "), if gone.len() > 12 { "; …" } else { "" })
}

/// An agent's entry ops on the page's guion (`POST script/entries`, a page's `ops` in `chapter/script`): written as one
/// write of the text they make, only the entries they remove going.
pub fn script_entries(app: &App, page: &Page, lang: &str, ops: &[script::EntryOp], dry: bool, by: &str) -> R {
    let lang = lang_of(app, &page.project, lang)?;
    if ops.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, r#"{"ops":[{"op":"set","entry":3,"text":"…","tag"?:"GRITO"},{"op":"add","item":7,"text":"…"},{"op":"remove","entry":5}]}"#));
    }
    let made = script::with_ops(&script::load(page, &lang), ops, &tag_names(app, &page.project)).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let body = ScriptBody { text: Some(made.text), pins: Some(made.pins), removes: made.removed, dry, ..ScriptBody::default() };
    script_write(app, page, &lang, body, by)
}

/// An edit_text's new words in item `n`'s entry, told as any write of the guion is (`announce_script`), its layer untouched: it says them already. -> what the agent is told, when there's something.
pub fn words_from_text(app: &App, page: &Page, lang: &str, n: u64, words: &str, by: &str) -> Result<Option<String>, ApiError> {
    let lang = lang_of(app, &page.project, lang)?;
    let got = script::words_from_text(page, &lang, n, words, by, &app.queue.live).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    Ok(match got {
        script::Words::Wrote => {
            announce_script(app, page, &lang, &script::view(page, &lang, &script::load(page, &lang), &tag_names(app, &page.project), &app.queue.live), by, None);
            None
        }
        script::Words::Theirs { by: who, says } => Some(format!("The guion is {who}'s, so its entry for item {n} keeps their words, «{says}»: the page says yours and `vstat` shows where they differ; if theirs should change, tell them in your reply.")),
        script::Words::Same | script::Words::NoEntry => None,
    })
}

/// The page's guion `v` (its view) told to every tab on the page as a `script` op (layer `script/<lang>`).
/// `notice`: the write replaced what another author had just written in the same entries (script.rs `stale`): that
/// author's tabs say so.
fn announce_script(app: &App, page: &Page, lang: &str, v: &Value, by: &str, notice: Option<&Value>) {
    let key = page.key();
    let (_, vers) = app.queue.live.versions(&key);
    let layer = format!("script/{lang}");
    let mut op = json!({"layer": layer, "kind": "script", "base": vers[&layer].as_u64().unwrap_or(0),
        "data": {"text": v["text"], "lang": lang, "version": v["version"], "entries": v["entries"], "by": by}});
    if let Some(n) = notice {
        op["data"]["notice"] = n.clone();
    }
    let _ = app.queue.announce(&key, &[op], by);
}

#[derive(Deserialize)]
pub struct PlaceBody {
    #[serde(default)]
    lang: String,
    id: String,
    x: f64,
    y: f64,
}

/// An entry placed at (x, y) of the page (PSD px): in the detected balloon or block under the point, else point
/// text there; its words cased and styled by its tag. -> {layer, n, in: "balloon" | "point", ops}.
pub fn script_place(app: &App, page: &Page, b: PlaceBody, by: &str) -> R {
    let lang = lang_of(app, &page.project, &b.lang)?;
    if !page.psd().exists() {
        return Err(err(StatusCode::CONFLICT, "the page has no PSD yet"));
    }
    let s = script::load(page, &lang);
    let e = s.entries.iter().find(|e| e.id == b.id).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("el guion de {lang} no tiene la entrada {}", b.id)))?;
    let tags = script::tags(&page.dir);
    let tag = tags.iter().find(|t| script::norm_tag(&t.name) == script::norm_tag(&e.tag)).or_else(|| tags.iter().find(|t| t.role == "dialogue")).cloned().unwrap_or_else(|| tags[0].clone());
    let fonts = app.cfg.fonts_dir.clone();
    let (ops, layer, n) = script::place_ops(page, &lang, e, &tag, b.x, b.y, &app.queue.live, |f| library::safe_rel(f).ok().and_then(|_| script::font_family(&fonts.join(f))));
    let t = app.queue.post_ops(page, &ops, by).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    script::set_placed(page, &lang, &b.id, &layer, n)?;
    // (the tabs open on the page see the entry placed)
    announce_script(app, page, &lang, &script::view(page, &lang, &script::load(page, &lang), &tag_names(app, &page.project), &app.queue.live), by, None);
    Ok(Json(json!({"ok": true, "layer": layer, "n": n, "in": if n.is_some() { "balloon" } else { "point" }, "seq": t.seq, "ops": t.ops})))
}

/// Ops on a page's texts told to the links (script.rs `ops_seen`): an entry that stopped or went back to following is
/// told to the tabs on the page.
pub fn ops_seen(app: &App, page: &Page, ops: &[Value], by: &str) {
    for lang in script::ops_seen(page, ops, by, &app.queue.live) {
        announce_script(app, page, &lang, &script::view(page, &lang, &script::load(page, &lang), &tag_names(app, &page.project), &app.queue.live), by, None);
    }
}

/// A live `script` op from a tab or an agent (api/page/ops): `{layer: "script/<lang>", kind: "script", data: {text,
/// pins?, base_version?, placed?, link?}}`, written as a PUT is.
pub fn script_op(app: &App, page: &Page, op: &Value, by: &str) -> Result<Value, ApiError> {
    let lang = op["layer"].as_str().and_then(|l| l.strip_prefix("script/")).ok_or_else(|| err(StatusCode::BAD_REQUEST, "a script op's layer is script/<lang>"))?;
    let b: ScriptBody = serde_json::from_value(op["data"].clone()).map_err(|e| err(StatusCode::BAD_REQUEST, format!("a script op's data is {{text, pins?, base_version?, placed?, link?}}: {e}")))?;
    Ok(script_write(app, page, lang, b, by)?.0)
}

async fn tags_get(State(app): S, Query(q): Query<P>) -> R {
    tags_answer(&app, &q.p)
}

async fn tags_put(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<TagsBody>) -> R {
    tags_write_followed(app, &q.p, b, who.0)
}

/// The tags written and their change on their way to the texts that follow them.
/// -> the tags' answer with `followed`: each followed tag's texts and pages, and why none when none.
pub fn tags_write_followed(app: std::sync::Arc<App>, project: &str, mut b: TagsBody, by: String) -> R {
    let except = b.follow_except.clone().map(|p| (p, b.follow_except_lang.clone().unwrap_or_default()));
    // (a font named by its file, as the tags say theirs: Capishot's family and face)
    let fonts = app.cfg.fonts_dir.clone();
    for f in &mut b.follow {
        font_by_file(&mut f.style, |file| library::safe_rel(file).ok().and_then(|_| script::font_names(&fonts.join(file)))).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    }
    let follow = b.follow.clone();
    let names: Vec<String> = b.tags.iter().map(|t| t.name.clone()).collect();
    let Json(mut out) = tags_write(&app, project, b, &by)?;
    if !follow.is_empty() {
        let work = app.cfg.root.join(project);
        let pages = script::pages_with_guion(&work);
        let mut said = vec![];
        for f in &follow {
            let (mut texts, mut on) = (0usize, 0usize);
            for (chapter, pg, langs) in &pages {
                let Ok(page) = Page::new(&app.cfg, project, chapter, pg) else { continue };
                let n = script::page_layers_with_tag(&page, &follow_langs(&except, chapter, pg, langs), &f.tag, &app.queue.live).len();
                texts += n;
                on += usize::from(n > 0 && page.psd().exists());
            }
            let known = names.iter().any(|n| script::norm_tag(n) == script::norm_tag(&f.tag));
            said.push(json!({"tag": f.tag, "texts": texts, "pages": on, "said": followed_said(&f.tag, &f.style, known, texts, on)}));
        }
        out["followed"] = json!(said);
        tokio::spawn(follow_tags(app.clone(), project.to_string(), follow, except, by));
    }
    Ok(Json(out))
}

/// A `follow`'s `font` that names a font file (`Fuentes/Lora-Bold.ttf`, as a tag's): its family and face, as Capishot's
/// `font` and `fontStyle`; a family's name stays. Err: a file the library doesn't have.
fn font_by_file(style: &mut Value, names: impl Fn(&str) -> Option<(String, String)>) -> Result<(), String> {
    let Some(f) = style["font"].as_str().map(str::to_string) else { return Ok(()) };
    let lower = f.to_ascii_lowercase();
    if !(lower.ends_with(".ttf") || lower.ends_with(".otf")) {
        return Ok(());
    }
    let (family, face) = names(&f).ok_or_else(|| format!("follow: no font {f} in the library (find_fonts lists them)"))?;
    style["font"] = json!(family);
    style["fontStyle"] = json!(face);
    // (what it said before, by file too)
    if let Some(from) = style.get_mut("from").filter(|v| v["font"].is_string()) {
        let was = from["font"].as_str().unwrap_or("").to_string();
        if let Some((fam, fc)) = (was.to_ascii_lowercase().ends_with(".ttf") || was.to_ascii_lowercase().ends_with(".otf")).then(|| names(&was)).flatten() {
            from["font"] = json!(fam);
            from["fontStyle"] = json!(fc);
        }
    }
    Ok(())
}

/// The languages of a page whose texts a tag's change takes (the caller's page: its language already followed there).
fn follow_langs(except: &Option<(String, String)>, chapter: &str, pg: &str, langs: &[String]) -> Vec<String> {
    match except {
        Some((p, lang)) if *p == format!("{chapter}/{pg}") => langs.iter().filter(|l| *l != lang && !lang.is_empty()).cloned().collect(),
        _ => langs.to_vec(),
    }
}

/// What a tag's `follow` does, in words: how many texts take it now, or why none.
fn followed_said(tag: &str, style: &Value, known: bool, texts: usize, pages: usize) -> String {
    if !known {
        return format!("{tag}: the work has no such tag, nothing followed");
    }
    if style.as_object().is_none_or(|o| o.keys().all(|k| k == "from")) {
        return format!("{tag}: its style says nothing to change, nothing followed");
    }
    if texts == 0 {
        return format!(
            "{tag}: no text follows it: none of the work's lettered texts comes from a `{tag}:` guion entry (a text lettered with no entry is TEXTO's; `GET script` says each entry's `layer`). Change those with letter_items or text_style"
        );
    }
    let only = if style.get("from").is_some() { ", each in what it still has of the tag's (what differs is that text's own)" } else { "" };
    format!("{tag}: {texts} text(s) on {pages} page(s) take it now{only}; a page every half second, an open copy following live")
}

/// A tag made or changed from a text (the agents' `tag_from_text`, what the app's Guardar en and Nueva etiqueta do): `tag` in the work's list, its
/// `change` (with `from`) on its way to the texts that follow it, the text's entry saying it. -> how many other pages' texts say that tag.
pub fn tag_saved(app: &std::sync::Arc<App>, page: &Page, tag: script::Tag, change: Value, lang: &str, layer: &str, by: &str) -> Result<Value, ApiError> {
    let work = app.cfg.root.join(&page.project);
    let mut list = script::tags(&work);
    match list.iter_mut().find(|t| script::norm_tag(&t.name) == script::norm_tag(&tag.name)) {
        Some(t) => *t = tag.clone(),
        None => list.push(tag.clone()),
    }
    let follow: Vec<Follow> = if change.as_object().is_some_and(|o| !o.is_empty()) { vec![Follow { tag: tag.name.clone(), style: change }] } else { vec![] };
    let body = TagsBody { tags: list, rename: None, follow, follow_except: None, follow_except_lang: None };
    let _ = tags_write_followed(app.clone(), &page.project, body, by.to_string())?;
    let names = tag_names(app, &page.project);
    if let Some(text) = script::retagged(page, lang, layer, &tag.name, &names, &app.queue.live) {
        let _ = script_write(app, page, lang, ScriptBody { text: Some(text), keep_look: true, ..ScriptBody::default() }, by)?;
    }
    let (mut texts, mut pages) = (0usize, 0usize);
    for (chapter, pg, langs) in script::pages_with_guion(&work) {
        if chapter == page.chapter && pg == page.page {
            continue;
        }
        let Ok(other) = Page::new(&app.cfg, &page.project, &chapter, &pg) else { continue };
        let n = script::page_layers_with_tag(&other, &langs, &tag.name, &app.queue.live).len();
        texts += n;
        pages += usize::from(n > 0);
    }
    Ok(json!({"other_pages": pages, "other_texts": texts}))
}

/// How many texts of the work say each tag, on how many pages: what a change of a tag reaches.
async fn tags_use(State(app): S, Query(q): Query<P>) -> R {
    library::project(&app.cfg, &q.p)?;
    let a = app.clone();
    let p = q.p.clone();
    let (names, texts, pages) = tokio::task::spawn_blocking(move || {
        let work = a.cfg.root.join(&p);
        let names: Vec<String> = script::tags(&work).into_iter().map(|t| t.name).collect();
        let (mut texts, mut pages) = (vec![0usize; names.len()], vec![0usize; names.len()]);
        for (chapter, pg, langs) in script::pages_with_guion(&work) {
            let Ok(page) = crate::library::Page::new(&a.cfg, &p, &chapter, &pg) else { continue };
            for (i, n) in script::page_counts(&page, &langs, &names, &a.queue.live).into_iter().enumerate() {
                texts[i] += n;
                pages[i] += usize::from(n > 0);
            }
        }
        (names, texts, pages)
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    let by: serde_json::Map<String, Value> = names.into_iter().zip(texts.into_iter().zip(pages)).map(|(n, (t, g))| (n, json!({"texts": t, "pages": g}))).collect();
    Ok(Json(json!({"use": by})))
}

/// The pause between two pages of a tag's change: each opens a session and writes its PSD, the people at work come first.
const FOLLOW_PAUSE: std::time::Duration = std::time::Duration::from_millis(500);

/// The ops of a tag's change on one page's texts.
fn follow_ops(layers: &[String], style: &Value) -> Vec<Value> {
    layers.iter().map(|l| json!({"layer": l, "kind": "style", "data": style})).collect()
}

/// The texts with each tag, on the work's pages, take what changed in it as far as they still follow it: as ops, as a person's
/// edit of each text, so open copies follow live; in the background, a page at a time.
async fn follow_tags(app: std::sync::Arc<App>, project: String, follow: Vec<Follow>, except: Option<(String, String)>, by: String) {
    let work = app.cfg.root.join(&project);
    let pages = script::pages_with_guion(&work);
    for f in follow {
        for (chapter, pg, langs) in &pages {
            // (the caller's page: its language already followed there; its others from here)
            let here = follow_langs(&except, chapter, pg, langs);
            let Ok(page) = crate::library::Page::new(&app.cfg, &project, chapter, pg) else { continue };
            let layers = script::page_layers_with_tag(&page, &here, &f.tag, &app.queue.live);
            if layers.is_empty() || !page.psd().exists() {
                continue;
            }
            if let Err(e) = app.queue.post_ops(&page, &follow_ops(&layers, &f.style), &by) {
                eprintln!("tag {} on {}: {e}", f.tag, page.key());
            }
            tokio::time::sleep(FOLLOW_PAUSE).await;
        }
    }
}

#[derive(Deserialize)]
struct PageQ {
    #[serde(default)]
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pg: String,
    #[serde(default)]
    lang: String,
}

impl PageQ {
    fn page(&self, app: &App) -> Result<Page, ApiError> {
        Ok(Page::new(&app.cfg, &self.p, &self.ch, &self.pg)?)
    }
}

async fn page_script_get(State(app): S, Query(q): Query<PageQ>) -> R {
    script_answer(&app, &q.page(&app)?, &q.lang)
}

async fn page_script_put(State(app): S, who: Who, Query(q): Query<PageQ>, Json(b): Json<ScriptBody>) -> R {
    script_write(&app, &q.page(&app)?, &q.lang, b, &who.0)
}

async fn page_script_place(State(app): S, who: Who, Query(q): Query<PageQ>, Json(b): Json<PlaceBody>) -> R {
    script_place(&app, &q.page(&app)?, b, &who.0)
}

// ---- the font library: every font file under fuentes/, its tags, upload and removal

fn tags_path(app: &App) -> PathBuf {
    app.cfg.fonts_dir.join(".tags.json")
}

fn read_tags(app: &App) -> BTreeMap<String, Vec<String>> {
    std::fs::read(tags_path(app)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Every font file (path under fuentes/, folders and hidden ones left out) with its size and tags.
async fn library_get(State(app): S, access: Access) -> R {
    let base = app.cfg.fonts_dir.clone();
    let tags = read_tags(&app);
    let list = tokio::task::spawn_blocking(move || {
        let mut out = vec![];
        fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, u64)>, depth: u32) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if e.file_name().to_string_lossy().starts_with('.') {
                    continue;
                }
                if p.is_dir() && depth < 4 {
                    walk(base, &p, out, depth + 1);
                } else if is_font(&p) {
                    if let Ok(rel) = p.strip_prefix(base) {
                        out.push((rel.to_string_lossy().replace('\\', "/"), e.metadata().map(|m| m.len()).unwrap_or(0)));
                    }
                }
            }
        }
        walk(&base, &base, &mut out, 0);
        out.sort();
        out
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    let all: std::collections::BTreeSet<&String> = tags.values().flatten().collect();
    // (then the fonts of the asker's scan's own library, marked: the picker shows both)
    let mut fonts: Vec<Value> = list.iter().map(|(f, n)| json!({"file": f, "bytes": n, "tags": tags.get(f).cloned().unwrap_or_default()})).collect();
    if let Some(scan) = access.scan {
        let mut own: Vec<(String, u64)> = std::fs::read_dir(scan_fonts_dir(&app.cfg.root, scan))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| is_font(&e.path()))
            .map(|e| (e.file_name().to_string_lossy().to_string(), e.metadata().map(|m| m.len()).unwrap_or(0)))
            .collect();
        own.sort();
        fonts.extend(own.into_iter().map(|(f, n)| json!({"file": format!(".scan/{scan}/{f}"), "bytes": n, "tags": [], "scan": true})));
    }
    Ok(Json(json!({
        "fonts": fonts,
        "tags": all,
    })))
}

fn is_font(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["ttf", "otf"].contains(&e.to_ascii_lowercase().as_str()))
}

/// A font file the library accepts: TrueType or OpenType by its first bytes, not by its name alone.
pub fn font_bytes_ok(b: &[u8]) -> bool {
    let be16 = |o: usize| b.get(o..o + 2).map(|x| u16::from_be_bytes([x[0], x[1]]) as usize);
    let be32 = |o: usize| b.get(o..o + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]]) as usize);
    let base = match b.get(..4) {
        Some(b"ttcf") => be32(12).unwrap_or(usize::MAX),
        Some([0, 1, 0, 0] | b"OTTO" | b"true") => 0,
        _ => return false,
    };
    // (its table of tables whole, every table inside the file, the ones any font has: a renamed file or a cut one stays out)
    let Some(n) = be16(base.saturating_add(4)).filter(|n| (1..=512).contains(n)) else { return false };
    let mut have = vec![];
    for i in 0..n {
        let rec = base + 12 + i * 16;
        let (Some(tag), Some(off), Some(len)) = (b.get(rec..rec + 4), be32(rec + 8), be32(rec + 12)) else { return false };
        if off.saturating_add(len) > b.len() {
            return false;
        }
        have.push(tag);
    }
    [&b"cmap"[..], b"head", b"hhea", b"hmtx", b"maxp", b"name"].iter().all(|t| have.contains(t))
}

/// A file or folder name a person typed, made safe for the disk (no paths, no hidden names).
pub fn safe_name(s: &str) -> Option<String> {
    let t: String = s.trim().chars().filter(|c| !['/', '\\', ':', '*', '?', '"', '<', '>', '|'].contains(c) && !c.is_control()).collect();
    let t = t.trim().trim_start_matches('.').to_string();
    (!t.is_empty() && t.len() <= 120).then_some(t)
}

/// The served manifest and the server's font links made again (pipeline/psd/fonts.py), after a font comes or goes.
async fn refresh_fonts(app: &App) -> Result<(), ApiError> {
    let t = &app.cfg.tools;
    let out = tokio::process::Command::new(&t.python)
        .current_dir(&t.cwd)
        .arg("psd/fonts.py")
        .arg(&app.cfg.root)
        .output()
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("fonts.py: {e}")))?;
    if !out.status.success() {
        return Err(err(StatusCode::INTERNAL_SERVER_ERROR, format!("fonts.py: {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or(""))));
    }
    app.fontfind.reload().await;
    Ok(())
}

#[derive(Deserialize)]
struct UploadQ {
    name: String,
    #[serde(default)]
    folder: String,
}

/// Operators add a font to the shared library (fuentes/<folder>/<name>); the browsers see it at once.
async fn font_upload(State(app): S, admin: Admin, Query(q): Query<UploadQ>, body: Bytes) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma suben fuentes a la biblioteca."));
    }
    crate::health::room(&app)?;
    let name = safe_name(&q.name).ok_or_else(|| err(StatusCode::BAD_REQUEST, "nombre de archivo inválido"))?;
    if !is_font(Path::new(&name)) || !font_bytes_ok(&body) {
        return Err(err(StatusCode::BAD_REQUEST, "solo archivos .ttf u .otf"));
    }
    let folder = if q.folder.trim().is_empty() { "Subidas".to_string() } else { safe_name(&q.folder).ok_or_else(|| err(StatusCode::BAD_REQUEST, "carpeta inválida"))? };
    let dir = app.cfg.fonts_dir.join(&folder);
    let path = dir.join(&name);
    if path.exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya hay una fuente {folder}/{name}")));
    }
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    write_atomic(&path, &body)?;
    refresh_fonts(&app).await?;
    Ok(Json(json!({"ok": true, "file": format!("{folder}/{name}")})))
}

/// A scan's own font library (pipeline/psd/fonts.py `scan_dir`): its people's fonts, seen only in its works.
pub fn scan_fonts_dir(root: &Path, scan: i64) -> PathBuf {
    root.join("fuentes-scans").join(scan.to_string())
}

/// The folder whose `fonts` the server's renders of a work look in (its scan's, with the common fonts and the scan's),
/// when its scan has fonts of its own; else the common one stays.
pub fn render_fonts_home(root: &Path, scan: Option<i64>) -> Option<PathBuf> {
    let scan = scan?;
    let home = root.join(".xdg-scans").join(scan.to_string());
    (scan_fonts_dir(root, scan).join("manifest.txt").is_file() && home.join("fonts").is_dir()).then_some(home)
}

/// A scan's manifest and render folder made again (fonts.py --scan), after one of its fonts comes.
async fn refresh_scan_fonts(app: &App, scan: i64) -> Result<(), ApiError> {
    let t = &app.cfg.tools;
    let out = tokio::process::Command::new(&t.python)
        .current_dir(&t.cwd)
        .arg("psd/fonts.py")
        .arg(&app.cfg.root)
        .arg("--scan")
        .arg(scan.to_string())
        .output()
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("fonts.py: {e}")))?;
    if !out.status.success() {
        return Err(err(StatusCode::INTERNAL_SERVER_ERROR, format!("fonts.py: {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or(""))));
    }
    Ok(())
}

/// Anyone with `puedeUsar` on the scan they're on adds a font to that scan's own library: only its works see it (the
/// picker, the pages, the server's renders); the common library stays the operators'.
async fn scan_font_upload(State(app): S, access: Access, Query(q): Query<UploadQ>, body: Bytes) -> R {
    let scan = access.user.and_then(|u| app.capibara.font_scan(u)).ok_or_else(|| {
        err(StatusCode::FORBIDDEN, "Para subir una fuente a la biblioteca de tu scan, entra con tu cuenta en un scan donde puedas usar Capikoma.")
    })?;
    crate::health::room(&app)?;
    let name = safe_name(&q.name).ok_or_else(|| err(StatusCode::BAD_REQUEST, "nombre de archivo inválido"))?;
    if !is_font(Path::new(&name)) || !font_bytes_ok(&body) {
        return Err(err(StatusCode::BAD_REQUEST, "solo archivos .ttf u .otf"));
    }
    let dir = scan_fonts_dir(&app.cfg.root, scan);
    let path = dir.join(&name);
    if path.exists() {
        return Err(err(StatusCode::CONFLICT, format!("Tu scan ya tiene una fuente llamada {name}.")));
    }
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    write_atomic(&path, &body)?;
    refresh_scan_fonts(&app, scan).await?;
    Ok(Json(json!({"ok": true, "scan": scan, "file": format!(".scan/{scan}/{name}")})))
}

/// A font file's SHA-256, kept by its size and time.
static FONT_SHA: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<PathBuf, (u64, std::time::SystemTime, String)>>> = std::sync::LazyLock::new(Default::default);

/// Each font of the library's SHA-256 (file -> sha): an import tells what the library already has without copying it.
async fn fonts_sha(State(app): S) -> R {
    let a = app.clone();
    let got = tokio::task::spawn_blocking(move || {
        let mut out = serde_json::Map::new();
        let mut stack = vec![a.cfg.fonts_dir.clone()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with('.') {
                    continue;
                }
                if p.is_dir() {
                    stack.push(p);
                } else if is_font(&p) {
                    let Ok(rel) = p.strip_prefix(&a.cfg.fonts_dir) else { continue };
                    out.insert(rel.to_string_lossy().replace('\\', "/"), json!(font_sha(&p)));
                }
            }
        }
        out
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    Ok(Json(json!({"sha": got})))
}

fn font_sha(p: &Path) -> String {
    use sha2::Digest;
    let Ok(md) = std::fs::metadata(p) else { return String::new() };
    let stamp = (md.len(), md.modified().unwrap_or(std::time::UNIX_EPOCH));
    if let Some((n, t, s)) = FONT_SHA.lock().unwrap().get(p) {
        if (*n, *t) == stamp {
            return s.clone();
        }
    }
    let Ok(bytes) = std::fs::read(p) else { return String::new() };
    let sha: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    FONT_SHA.lock().unwrap().insert(p.to_path_buf(), (stamp.0, stamp.1, sha.clone()));
    sha
}

#[derive(Deserialize)]
struct FileQ {
    file: String,
}

/// Owners take a font out of the library: it goes to <root>/.capikoma/fonts-trash/<ms>/ (texts already set in it
/// keep their pixels; Capishot lists it as missing when they are edited).
async fn font_delete(State(app): S, admin: Admin, Query(q): Query<FileQ>) -> R {
    if !admin.0 {
        return Err(err(StatusCode::FORBIDDEN, "Solo los operadores de Capikoma quitan fuentes de la biblioteca."));
    }
    library::safe_rel(&q.file).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    let src = app.cfg.fonts_dir.join(&q.file);
    if !is_font(&src) || !src.is_file() {
        return Err(err(StatusCode::NOT_FOUND, "esa fuente no está en la biblioteca"));
    }
    let to = app.cfg.root.join(".capikoma").join("fonts-trash").join(now_ms().to_string()).join(&q.file);
    std::fs::create_dir_all(to.parent().unwrap()).map_err(anyhow::Error::from)?;
    std::fs::rename(&src, &to).map_err(anyhow::Error::from)?;
    let mut tags = read_tags(&app);
    if tags.remove(&q.file).is_some() {
        write_atomic(&tags_path(&app), &serde_json::to_vec_pretty(&tags).map_err(anyhow::Error::from)?)?;
    }
    refresh_fonts(&app).await?;
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct FontTagsBody {
    file: String,
    tags: Vec<String>,
}

/// A font's tags (any account): words to find it by ("diálogo", "gritos", "a mano").
async fn font_tags_put(State(app): S, Json(b): Json<FontTagsBody>) -> R {
    library::safe_rel(&b.file).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    if !app.cfg.fonts_dir.join(&b.file).is_file() {
        return Err(err(StatusCode::NOT_FOUND, "esa fuente no está en la biblioteca"));
    }
    let mut tags = read_tags(&app);
    let clean = clean_tags(&b.tags);
    if clean.is_empty() {
        tags.remove(&b.file);
    } else {
        tags.insert(b.file.clone(), clean.clone());
    }
    write_atomic(&tags_path(&app), &serde_json::to_vec_pretty(&tags).map_err(anyhow::Error::from)?)?;
    Ok(Json(json!({"file": b.file, "tags": clean})))
}

/// Tags as kept: trimmed, lower case, each once, at most 12 of up to 30 characters.
pub fn clean_tags(tags: &[String]) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for t in tags {
        let t: String = t.trim().to_lowercase().chars().take(30).collect();
        if !t.is_empty() && !out.contains(&t) {
            out.push(t);
        }
    }
    out.truncate(12);
    out
}

// ---- who works on a work: the outside agents (the PCs' workers are in api/gpu/status)

/// Every outside agent seen in the last hour on the works the person lists, of one work (`p`) or all.
async fn agents_live(State(app): S, access: Access, Query(q): Query<P>) -> R {
    let tokens = app.agent_tokens.list(None);
    let list: Vec<Value> = crate::agentapi::live_all()
        .into_iter()
        .filter(|s| {
            let link = tokens.iter().find(|t| t.id == s.id);
            live_shown(&s.key, link.map_or(&[][..], |t| &t.projects), link.is_some_and(|t| t.user.is_some() && t.user == access.user), &q.p, |w| access.shown(w))
        })
        .map(|s| json!(s))
        .collect();
    Ok(Json(json!({"agents": list})))
}

/// Whether an agent's session is one of the list `p` asks for (none: every work the person lists, `shown`): by its
/// page's work; one that connected and is on no page yet (`key` empty) by its link's works, and a link for every work
/// (`*`) by whose it is (`mine`). (With no page it was listed only to the administrator's password: a person who had
/// just connected their agent saw nobody in Configuración.)
pub(crate) fn live_shown(key: &str, link_works: &[String], mine: bool, p: &str, shown: impl Fn(&str) -> bool) -> bool {
    let of = |w: &str| shown(w) && (p.is_empty() || w == p);
    match key.split('/').next().filter(|w| !w.is_empty()) {
        Some(w) => of(w),
        None => link_works.iter().any(|w| if w == "*" { (mine || shown("")) && (p.is_empty() || shown(p)) } else { of(w) }),
    }
}

#[cfg(test)]
mod follow_tests {
    use super::*;

    #[test]
    fn an_agent_on_no_page_yet_is_listed_by_its_links_works() {
        let mine = |w: &str| ["sbr", "yeo"].contains(&w);
        let works = |l: &[&str]| l.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        assert!(live_shown("sbr/c1/p1", &[], false, "", mine));
        assert!(!live_shown("otra/c1/p1", &works(&["sbr"]), true, "", mine), "on a page: by that page's work");
        assert!(live_shown("", &works(&["sbr"]), false, "", mine), "just connected: its link opens a work of mine");
        assert!(live_shown("", &works(&["otra", "yeo"]), false, "yeo", mine));
        assert!(!live_shown("", &works(&["sbr"]), false, "yeo", mine), "another work's list");
        assert!(!live_shown("", &works(&["otra"]), false, "", mine));
        assert!(live_shown("", &works(&["*"]), true, "", mine), "a link for every work: its maker's");
        assert!(!live_shown("", &works(&["*"]), false, "", mine));
        assert!(live_shown("", &works(&["*"]), false, "", |_| true), "the administrator's password lists them all");
        assert!(!live_shown("", &[], false, "", mine), "a link that's gone");
    }

    #[test]
    fn a_tags_change_as_ops_on_its_texts() {
        let ops = follow_ops(&["lang_es/fragment_1_1".to_string(), "lang_en/fragment_1_1".to_string()], &json!({"color": "#ff0000", "stroke": {"width": 2, "color": "#000000"}}));
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[1], json!({"layer": "lang_en/fragment_1_1", "kind": "style", "data": {"color": "#ff0000", "stroke": {"width": 2, "color": "#000000"}}}));
    }

    /// The letterer's bug 5: a follow's font named by its file, as tags say theirs, went to Capishot as a family that
    /// doesn't exist and no text changed. Now it's the file's family and face; a file the library lacks is refused.
    #[test]
    fn a_follow_s_font_file_is_its_family_and_face() {
        let names = |f: &str| (f == "Fuentes CON TILDE/Lora-Bold.ttf" || f == "Fuentes CON TILDE/Lora-Regular.ttf").then(|| ("Lora".to_string(), if f.contains("Bold") { "Bold" } else { "Regular" }.to_string()));
        let mut st = json!({"font": "Fuentes CON TILDE/Lora-Bold.ttf", "from": {"font": "Fuentes CON TILDE/Lora-Regular.ttf"}});
        font_by_file(&mut st, names).unwrap();
        assert_eq!(st, json!({"font": "Lora", "fontStyle": "Bold", "from": {"font": "Lora", "fontStyle": "Regular"}}));
        let mut fam = json!({"font": "Lora", "fontStyle": "Bold"});
        font_by_file(&mut fam, names).unwrap();
        assert_eq!(fam, json!({"font": "Lora", "fontStyle": "Bold"}), "a family's name stays");
        assert!(font_by_file(&mut json!({"font": "Nada/No.ttf"}), names).unwrap_err().contains("no font Nada/No.ttf"));
    }

    /// The answer says how many texts a follow took, or why none.
    #[test]
    fn a_follow_says_how_many_it_took_or_why_none() {
        let st = json!({"font": "Lora", "fontStyle": "Bold"});
        assert!(followed_said("RELATO", &st, true, 27, 9).starts_with("RELATO: 27 text(s) on 9 page(s) take it now"));
        let none = followed_said("RELATO", &st, true, 0, 0);
        assert!(none.contains("no text follows it") && none.contains("`RELATO:` guion entry"), "{none}");
        assert!(followed_said("RELATOS", &st, false, 0, 0).contains("no such tag"));
        assert!(followed_said("RELATO", &json!({"from": {}}), true, 3, 1).contains("says nothing"));
    }

    /// The letterer's bug 9: tags sent back to change a font no longer turn a look on; one sent with `look` says so.
    #[test]
    fn a_look_is_only_what_is_sent_and_said_when_it_starts() {
        let t = |look: Option<bool>| script::Tag { look, ..serde_json::from_value(json!({"name": "RELATO", "role": "narration", "font": "a/Lora-Bold.ttf"})).unwrap() };
        assert!(looks_now(&[t(None)], &[t(None)]).is_empty());
        assert_eq!(looks_now(&[t(None)], &[t(Some(true))]), vec!["RELATO".to_string()]);
        assert!(looks_now(&[t(Some(true))], &[t(Some(true))]).is_empty(), "already one: nothing new to say");
    }

    #[test]
    fn a_body_without_follow_reads_as_before() {
        let b: TagsBody = serde_json::from_value(json!({"tags": []})).unwrap();
        assert!(b.follow.is_empty() && b.follow_except.is_none() && b.rename.is_none());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_default_on_and_missing_keys_stay_on() {
        let s: Settings = serde_json::from_str(r#"{"paid_ai": false}"#).unwrap();
        assert_eq!(s, Settings { paid_ai: false, final_check: false, sfx_ai: false, agents: true });
        assert_eq!(Settings::default(), Settings { paid_ai: true, final_check: false, sfx_ai: false, agents: true });
    }

    #[tokio::test]
    async fn a_scans_fonts_are_its_own() {
        use axum::body::Body;
        use axum::http::{header, Request};
        use crate::capibara::testing::{app_in, person, scan};
        use tower::ServiceExt;
        let root = std::env::temp_dir().join(format!("capikoma-scanfonts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("fuentes")).unwrap();
        // (fonts.py's part, by hand: `true` stands for it)
        let app = app_in(&root, crate::config::Tools { python: "true".into(), cwd: root.clone(), ..Default::default() });
        let ana = person(&app, 5, "ana", vec![scan(12)]);
        let beto = person(&app, 6, "beto", vec![scan(13)]);
        let carla = person(&app, 7, "carla", vec![crate::capibara::Scan { puede_usar: false, ..scan(12) }]);
        let r = crate::api::router(app.clone());
        let ask = |method: &str, path: &str, body: Vec<u8>, session: &str| {
            let b = Request::builder().method(method).uri(format!("/{path}")).header(header::COOKIE, format!("vs_session={session}"));
            r.clone().oneshot(b.body(Body::from(body)).unwrap())
        };
        let font = font_like(&[b"cmap", b"head", b"hhea", b"hmtx", b"maxp", b"name"], &[0, 1, 0, 0]);
        let text = |res: axum::response::Response| async move { String::from_utf8(axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap() };

        // a member with puedeUsar: to their scan's library, never the common one
        let res = ask("POST", "api/fonts/scan?name=Propia.ttf", font.clone(), &ana.session).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(text(res).await.contains(r#""file":".scan/12/Propia.ttf""#));
        assert!(scan_fonts_dir(&root, 12).join("Propia.ttf").is_file());
        assert!(!root.join("fuentes").join("Propia.ttf").exists());
        assert_eq!(ask("POST", "api/fonts/scan?name=Propia.ttf", font.clone(), &ana.session).await.unwrap().status(), StatusCode::CONFLICT);
        assert_eq!(ask("POST", "api/fonts/scan?name=x.ttf", b"hola".to_vec(), &ana.session).await.unwrap().status(), StatusCode::BAD_REQUEST);
        // without puedeUsar: no
        assert_eq!(ask("POST", "api/fonts/scan?name=Otra.ttf", font.clone(), &carla.session).await.unwrap().status(), StatusCode::FORBIDDEN);
        // the common library stays the operators'
        assert_eq!(ask("POST", "api/fonts/upload?name=Otra.ttf", font.clone(), &ana.session).await.unwrap().status(), StatusCode::FORBIDDEN);

        // the manifest: the common one, then the asker's scan's; its files only for that scan's people
        std::fs::write(root.join("fuentes").join("manifest.txt"), "# h\nComun | Regular | fonts/Comun.ttf | Latn | - | - | a | fuentes\n").unwrap();
        std::fs::write(scan_fonts_dir(&root, 12).join("manifest.txt"), "# h\nPropia | Regular | fonts/.scan/12/Propia.ttf | Latn | - | - | b | scan 12\n").unwrap();
        let theirs = text(ask("GET", "fonts/manifest.txt", vec![], &ana.session).await.unwrap()).await;
        assert!(theirs.contains("fonts/Comun.ttf") && theirs.contains("fonts/.scan/12/Propia.ttf"), "{theirs}");
        let others = text(ask("GET", "fonts/manifest.txt", vec![], &beto.session).await.unwrap()).await;
        assert!(others.contains("fonts/Comun.ttf") && !others.contains("Propia"), "{others}");
        assert_eq!(ask("GET", "fonts/.scan/12/Propia.ttf", vec![], &ana.session).await.unwrap().status(), StatusCode::OK);
        assert_eq!(ask("GET", "fonts/.scan/12/Propia.ttf", vec![], &beto.session).await.unwrap().status(), StatusCode::NOT_FOUND);

        // the picker's list: the common library, then the scan's own, marked
        let list = text(ask("GET", "api/fonts/library", vec![], &ana.session).await.unwrap()).await;
        assert!(list.contains(r#""file":".scan/12/Propia.ttf""#) && list.contains(r#""scan":true"#), "{list}");
        assert!(!text(ask("GET", "api/fonts/library", vec![], &beto.session).await.unwrap()).await.contains("Propia"));

        // the server's renders of the scan's works find them; another scan's works keep the common folder
        assert_eq!(render_fonts_home(&root, Some(12)), None, "no render folder yet");
        std::fs::create_dir_all(root.join(".xdg-scans/12/fonts")).unwrap();
        assert_eq!(render_fonts_home(&root, Some(12)), Some(root.join(".xdg-scans/12")));
        assert_eq!(render_fonts_home(&root, Some(13)), None);
        assert_eq!(render_fonts_home(&root, None), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn names_made_safe() {
        assert_eq!(safe_name(" ../Mi Fuente.ttf ").as_deref(), Some("Mi Fuente.ttf"));
        assert_eq!(safe_name("a/b\\c.ttf").as_deref(), Some("abc.ttf"));
        assert_eq!(safe_name("..."), None);
        assert_eq!(safe_name(""), None);
    }

    #[test]
    fn tags_trimmed_once_lowercase() {
        let t = clean_tags(&["Diálogo".into(), " diálogo ".into(), "".into(), "A mano".into()]);
        assert_eq!(t, vec!["diálogo".to_string(), "a mano".to_string()]);
    }

    /// A little font's bytes: the table of tables and the tables any font has.
    fn font_like(tables: &[&[u8; 4]], magic: &[u8; 4]) -> Vec<u8> {
        let mut b = magic.to_vec();
        b.extend((tables.len() as u16).to_be_bytes());
        b.extend([0u8; 6]);
        for t in tables {
            b.extend(*t);
            b.extend([0u8; 4]);
            b.extend(0u32.to_be_bytes());
            b.extend(0u32.to_be_bytes());
        }
        b
    }

    #[test]
    fn a_font_is_told_by_its_tables_not_its_name() {
        let good = [b"cmap", b"head", b"hhea", b"hmtx", b"maxp", b"name"];
        assert!(font_bytes_ok(&font_like(&good, &[0, 1, 0, 0])));
        assert!(font_bytes_ok(&font_like(&good, b"OTTO")));
        assert!(!font_bytes_ok(b"<html>not a font</html>"), "another kind of file");
        assert!(!font_bytes_ok(&font_like(&good[..3], &[0, 1, 0, 0])), "tables missing");
        let mut cut = font_like(&good, &[0, 1, 0, 0]);
        cut.truncate(30);
        assert!(!font_bytes_ok(&cut), "cut short");
        let mut lying = font_like(&good, &[0, 1, 0, 0]);
        lying[12 + 8..12 + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(!font_bytes_ok(&lying), "a table past the file's end");
        let mut huge = font_like(&good, &[0, 1, 0, 0]);
        huge[4..6].copy_from_slice(&u16::MAX.to_be_bytes());
        assert!(!font_bytes_ok(&huge), "more tables than a font has");
    }
}
