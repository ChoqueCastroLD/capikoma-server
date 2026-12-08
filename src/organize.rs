//! Organizing a work's files from the menus: folders of chapters (made, renamed, removed), chapters duplicated, the
//! work's title, the work archived or removed. Several people and agents work on one work at once, so a change that
//! moves or removes something waits until no AI job is on it, and every open browser hears of it (Event::Library):
//! its menus follow, and a page whose chapter moved opens at the new place.

use crate::api::{chapter_name_ok, err, move_chapter, trash_chapter, trash_page, Access, ApiError, Who};
use crate::library;
use crate::store::now_ms;
use crate::App;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

type S = State<Arc<App>>;
type R<T = Json<Value>> = Result<T, ApiError>;

pub fn router() -> Router<Arc<App>> {
    Router::new()
        .route("/api/pages/move", post(pages_move))
        .route("/api/chapter/split", post(chapter_split))
        .route("/api/folder/new", post(folder_new))
        .route("/api/folder/rename", post(folder_rename))
        .route("/api/folder/delete", post(folder_delete))
        .route("/api/chapter/duplicate", post(chapter_duplicate))
        .route("/api/project/title", post(project_title))
        .route("/api/project/archive", post(project_archive))
        .route("/api/project/delete", post(project_delete))
        .route("/api/projects/archived", get(projects_archived))
}

/// Tells every open browser on the work.
pub fn announce(app: &App, project: &str, data: Value) {
    let _ = app.events.send(crate::Event::Library { project: project.to_string(), data });
}

/// The AI jobs still to finish on chapters of `project` that `hit` takes.
fn busy_on(app: &App, project: &str, hit: impl Fn(&str, &str) -> bool) -> usize {
    app.queue.list().iter().filter(|j| j.project == project && !j.finished() && hit(&j.chapter, &j.page)).count()
}

fn refuse(n: usize, what: &str) -> Result<(), ApiError> {
    if n == 0 {
        return Ok(());
    }
    Err(err(StatusCode::CONFLICT, format!("hay {n} trabajo{} en curso en {what}: espera a que termine{} o detenlo", if n == 1 { "" } else { "s" }, if n == 1 { "" } else { "n" })))
}

/// Refused while a job is on chapter `ch` (or, for a folder, on a chapter inside it), or a page of it has unsaved changes.
pub fn not_busy(app: &App, project: &str, ch: &str) -> Result<(), ApiError> {
    let inside = format!("{ch}/");
    refuse(busy_on(app, project, |c, _| c == ch || c.starts_with(&inside)), ch)?;
    not_unsaved(app, project, |c, _| c == ch || c.starts_with(&inside))
}

pub fn not_busy_page(app: &App, project: &str, ch: &str, pg: &str) -> Result<(), ApiError> {
    refuse(busy_on(app, project, |c, p| c == ch && p == pg), &format!("{ch}/{pg}"))?;
    not_unsaved(app, project, |c, p| c == ch && p == pg)
}

/// Refused while a page that `hit` takes has changes only its session holds (capisess.rs): its PSD is written within
/// a few seconds, moving it before would leave them out.
pub fn not_unsaved(app: &App, project: &str, hit: impl Fn(&str, &str) -> bool) -> Result<(), ApiError> {
    let pre = format!("{project}/");
    let n = app.queue.unsaved_where(|k| k.strip_prefix(&pre).and_then(|r| r.rsplit_once('/')).is_some_and(|(c, p)| hit(c, p)));
    if n == 0 {
        return Ok(());
    }
    Err(err(StatusCode::CONFLICT, "se están guardando cambios de la página: prueba de nuevo en unos segundos"))
}

#[derive(Deserialize)]
struct P {
    p: String,
}

#[derive(Deserialize)]
struct PathBody {
    path: String,
    #[serde(default)]
    to: String,
}

/// The chapters of a work inside folder `path`.
fn chapters_in(app: &App, project: &str, path: &str) -> Result<Vec<String>, ApiError> {
    let inside = format!("{path}/");
    Ok(library::project(&app.cfg, project)?.chapters.into_iter().filter(|c| c.starts_with(&inside)).collect())
}

/// An empty folder to put chapters in.
async fn folder_new(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<PathBody>) -> R {
    library::project(&app.cfg, &q.p)?;
    let path = b.path.trim().trim_matches('/').to_string();
    chapter_name_ok(&path)?;
    let dir = app.cfg.root.join(&q.p).join("raw").join(&path);
    if dir.exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya existe {path}")));
    }
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    announce(&app, &q.p, json!({"kind": "folder", "to": path, "by": who.0}));
    Ok(Json(json!({"ok": true, "path": path})))
}

/// The chapters of a work inside `folder` (all of them: empty) brought back from the bucket, before they move or go
/// to the trash: off the disk they'd stay under the old name, or out of the trash (bucket.rs).
async fn back(app: &App, p: &str, folder: &str) -> Result<(), ApiError> {
    if let Some(bucket) = &app.bucket {
        bucket.ensure_folder(p, folder).await.map_err(|e| {
            tracing::warn!("bucket: bringing {p}/{folder} back: {e:#}");
            err(StatusCode::SERVICE_UNAVAILABLE, crate::bucket::NOT_BACK)
        })?;
    }
    Ok(())
}

/// A folder renamed or moved (`to`): every chapter inside goes with it, then what is left of the folder.
async fn folder_rename(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<PathBody>) -> R {
    let (from, to) = (b.path.trim().trim_matches('/').to_string(), b.to.trim().trim_matches('/').to_string());
    chapter_name_ok(&from)?;
    chapter_name_ok(&to)?;
    if from == to {
        return Ok(Json(json!({"ok": true})));
    }
    // (its chapters off the disk back first: they'd stay under the old name, bucket.rs)
    back(&app, &q.p, &from).await?;
    if to.starts_with(&format!("{from}/")) {
        return Err(err(StatusCode::BAD_REQUEST, "una carpeta no puede ir dentro de sí misma"));
    }
    let raw = app.cfg.root.join(&q.p).join("raw");
    if !raw.join(&from).is_dir() {
        return Err(err(StatusCode::NOT_FOUND, format!("no existe la carpeta {from}")));
    }
    if raw.join(&to).exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya existe {to}")));
    }
    not_busy(&app, &q.p, &from)?;
    let chapters = chapters_in(&app, &q.p, &from)?;
    let mut moved = vec![];
    for ch in &chapters {
        let dest = format!("{to}{}", &ch[from.len()..]);
        move_chapter(&app, &q.p, ch, &dest)?;
        moved.push(json!([ch, dest]));
    }
    // what is left (empty folders inside): moved as it is
    if raw.join(&from).exists() {
        std::fs::create_dir_all(raw.join(&to).parent().unwrap()).map_err(anyhow::Error::from)?;
        if raw.join(&to).exists() {
            let _ = remove_empty(&raw.join(&from));
        } else {
            std::fs::rename(raw.join(&from), raw.join(&to)).map_err(anyhow::Error::from)?;
        }
    }
    announce(&app, &q.p, json!({"kind": "folder_moved", "from": from, "to": to, "chapters": moved, "by": who.0}));
    Ok(Json(json!({"ok": true, "chapters": moved})))
}

/// Removes `dir` when nothing but empty folders is in it.
fn remove_empty(dir: &std::path::Path) -> std::io::Result<bool> {
    let mut empty = true;
    for e in std::fs::read_dir(dir)?.flatten() {
        let p = e.path();
        if p.is_dir() {
            if !remove_empty(&p)? {
                empty = false;
            }
        } else {
            empty = false;
        }
    }
    if empty {
        std::fs::remove_dir(dir)?;
    }
    Ok(empty)
}

/// A folder removed: its chapters go to the work's trash (they can be brought back from there), then the folder.
async fn folder_delete(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<PathBody>) -> R {
    let path = b.path.trim().trim_matches('/').to_string();
    chapter_name_ok(&path)?;
    let raw = app.cfg.root.join(&q.p).join("raw");
    if !raw.join(&path).is_dir() {
        return Err(err(StatusCode::NOT_FOUND, format!("no existe la carpeta {path}")));
    }
    not_busy(&app, &q.p, &path)?;
    back(&app, &q.p, &path).await?;
    let chapters = chapters_in(&app, &q.p, &path)?;
    for ch in &chapters {
        trash_chapter(&app, &q.p, ch)?;
    }
    if raw.join(&path).exists() && !remove_empty(&raw.join(&path)).map_err(anyhow::Error::from)? {
        return Err(err(StatusCode::CONFLICT, format!("quedaron archivos sueltos en {path}")));
    }
    announce(&app, &q.p, json!({"kind": "folder_deleted", "from": path, "chapters": chapters, "by": who.0}));
    Ok(Json(json!({"ok": true, "chapters": chapters.len()})))
}

#[derive(Deserialize)]
struct ChQ {
    p: String,
    ch: String,
}

#[derive(Deserialize)]
struct To {
    to: String,
}

fn copy_dir(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)?.flatten() {
        let p = e.path();
        let dest = to.join(e.file_name());
        if p.is_dir() {
            copy_dir(&p, &dest)?;
        } else {
            std::fs::copy(&p, &dest)?;
        }
    }
    Ok(())
}

/// A copy of a chapter (raws, PSDs, views, history) under another name; its notes stay with the original.
async fn chapter_duplicate(State(app): S, who: Who, Query(q): Query<ChQ>, Json(b): Json<To>) -> R {
    library::project(&app.cfg, &q.p)?;
    chapter_name_ok(&q.ch)?;
    let to = b.to.trim().trim_matches('/').to_string();
    chapter_name_ok(&to)?;
    let dir = app.cfg.root.join(&q.p);
    if dir.join("raw").join(&to).exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya existe {to}")));
    }
    let a = app.clone();
    let (p, ch, dest) = (q.p.clone(), q.ch.clone(), to.clone());
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let dir = a.cfg.root.join(&p);
        for d in library::chapter_dirs(&dir, &ch) {
            let rel = d.strip_prefix(&dir)?.to_string_lossy().replace('\\', "/");
            let base = rel.strip_suffix(&ch).unwrap_or(&rel).to_string();
            copy_dir(&d, &dir.join(format!("{base}{dest}")))?;
        }
        Ok(())
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))??;
    announce(&app, &q.p, json!({"kind": "copied", "from": q.ch, "to": to, "by": who.0}));
    Ok(Json(json!({"ok": true, "to": to})))
}

#[derive(Deserialize)]
struct Title {
    title: String,
}

/// The work's title (rules.yaml `obra.titulo`), the rest of the file as it was.
async fn project_title(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<Title>) -> R {
    library::project(&app.cfg, &q.p)?;
    let title = b.title.trim().replace(['\n', '\r'], " ");
    if title.is_empty() || title.chars().count() > 120 {
        return Err(err(StatusCode::BAD_REQUEST, "título inválido"));
    }
    let path = app.cfg.root.join(&q.p).join("rules.yaml");
    let one = crate::rulesform::WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let out = with_title(&text, &title);
    serde_yaml::from_str::<serde_yaml::Value>(&out).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("rules.yaml: {e}")))?;
    crate::store::write_atomic(&path, out.as_bytes())?;
    drop(one);
    announce(&app, &q.p, json!({"kind": "title", "to": title, "by": who.0}));
    Ok(Json(json!({"ok": true, "title": title})))
}

/// `text` (a rules.yaml) with `obra.titulo` set to `title`, every other line kept (comments too).
pub fn with_title(text: &str, title: &str) -> String {
    let quoted = serde_json::to_string(title).unwrap_or_default();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let obra = lines.iter().position(|l| l.trim_end() == "obra:");
    match obra {
        Some(i) => {
            let end = lines.iter().skip(i + 1).position(|l| !l.is_empty() && !l.starts_with([' ', '\t', '#'])).map_or(lines.len(), |k| i + 1 + k);
            let indent = lines[i + 1..end].iter().find(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#')).map(|l| l.len() - l.trim_start().len()).unwrap_or(2);
            match (i + 1..end).find(|&k| lines[k].trim_start().starts_with("titulo:")) {
                Some(k) => lines[k] = format!("{}titulo: {quoted}", &lines[k][..lines[k].len() - lines[k].trim_start().len()]),
                None => lines.insert(i + 1, format!("{}titulo: {quoted}", " ".repeat(indent))),
            }
        }
        None => {
            lines.insert(0, format!("obra:\n  titulo: {quoted}"));
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

#[derive(Deserialize)]
struct Archive {
    archived: bool,
}

/// Owners archive a work (out of every list, its files kept in `<library>/_archived/`) or bring it back.
async fn project_archive(State(app): S, who: Who, Query(q): Query<P>, Json(b): Json<Archive>) -> R {
    library::safe_rel(&q.p).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    if q.p.contains('/') || q.p.starts_with(['.', '_']) {
        return Err(err(StatusCode::BAD_REQUEST, "obra inválida"));
    }
    let live = app.cfg.root.join(&q.p);
    let shelf = app.cfg.root.join("_archived").join(&q.p);
    let (from, to) = if b.archived { (&live, &shelf) } else { (&shelf, &live) };
    if !from.join("raw").is_dir() {
        return Err(err(StatusCode::NOT_FOUND, format!("no existe la obra {}", q.p)));
    }
    if to.exists() {
        return Err(err(StatusCode::CONFLICT, format!("ya hay una obra {}", q.p)));
    }
    refuse(busy_on(&app, &q.p, |_, _| true), &q.p)?;
    if b.archived {
        back(&app, &q.p, "").await?;
    }
    std::fs::create_dir_all(to.parent().unwrap()).map_err(anyhow::Error::from)?;
    std::fs::rename(from, to).map_err(anyhow::Error::from)?;
    announce(&app, &q.p, json!({"kind": if b.archived { "archived" } else { "unarchived" }, "by": who.0}));
    Ok(Json(json!({"ok": true})))
}

/// A work removed: it goes to `<library>/.trash/<work>-<ms>/` (an operator can bring it back from there).
async fn project_delete(State(app): S, who: Who, Query(q): Query<P>) -> R {
    library::safe_rel(&q.p).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    if q.p.contains('/') || q.p.starts_with(['.', '_']) {
        return Err(err(StatusCode::BAD_REQUEST, "obra inválida"));
    }
    let shelf = app.cfg.root.join("_archived").join(&q.p);
    let from = if app.cfg.root.join(&q.p).join("raw").is_dir() { app.cfg.root.join(&q.p) } else if shelf.join("raw").is_dir() { shelf } else {
        return Err(err(StatusCode::NOT_FOUND, format!("no existe la obra {}", q.p)));
    };
    refuse(busy_on(&app, &q.p, |_, _| true), &q.p)?;
    back(&app, &q.p, "").await?;
    let to = app.cfg.root.join(".trash").join(format!("{}-{}", q.p, now_ms()));
    std::fs::create_dir_all(to.parent().unwrap()).map_err(anyhow::Error::from)?;
    std::fs::rename(&from, &to).map_err(anyhow::Error::from)?;
    announce(&app, &q.p, json!({"kind": "deleted_work", "by": who.0}));
    Ok(Json(json!({"ok": true})))
}

/// The archived works of the scan the person is on.
async fn projects_archived(State(app): S, access: Access) -> R {
    let shelf = app.cfg.root.join("_archived");
    let mut out = vec![];
    if let Ok(rd) = std::fs::read_dir(&shelf) {
        for e in rd.flatten() {
            let id = e.file_name().to_string_lossy().to_string();
            if e.path().join("raw").is_dir() && access.shown(&id) {
                let title = library::rules_obra(&e.path()).get("titulo").and_then(|v| v.as_str()).map(str::to_string);
                out.push(json!({"id": id, "title": title}));
            }
        }
    }
    Ok(Json(json!(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_title_changes_and_nothing_else() {
        let t = "# reglas\nobra:\n  titulo: Viejo\n  idiomas: [es, en]\nglosario:\n  - {original: a, traduccion: b}\n";
        let out = with_title(t, "Nuevo: \"dos\"");
        assert!(out.starts_with("# reglas\nobra:\n  titulo: \"Nuevo: \\\"dos\\\"\"\n  idiomas: [es, en]\nglosario:"));
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        assert_eq!(v["obra"]["titulo"].as_str(), Some("Nuevo: \"dos\""));
        // without a title, or without obra at all
        let v: serde_yaml::Value = serde_yaml::from_str(&with_title("obra:\n    idiomas: [es]\n", "X")).unwrap();
        assert_eq!((v["obra"]["titulo"].as_str(), v["obra"]["idiomas"][0].as_str()), (Some("X"), Some("es")));
        let v: serde_yaml::Value = serde_yaml::from_str(&with_title("glosario: []\n", "Y")).unwrap();
        assert_eq!(v["obra"]["titulo"].as_str(), Some("Y"));
    }

    #[test]
    fn empty_folders_go_and_full_ones_stay() {
        let d = std::env::temp_dir().join(format!("capikoma-org-{}", now_ms()));
        std::fs::create_dir_all(d.join("a/b/c")).unwrap();
        assert!(remove_empty(&d.join("a")).unwrap());
        std::fs::create_dir_all(d.join("x/y")).unwrap();
        std::fs::write(d.join("x/y/p001.jpg"), b"x").unwrap();
        assert!(!remove_empty(&d.join("x")).unwrap());
        assert!(d.join("x/y/p001.jpg").exists());
        std::fs::remove_dir_all(&d).ok();
    }
}

// ---- pages between chapters ----

/// A chapter off the disk brought back from the bucket before its pages move (bucket.rs).
async fn back_chapter(app: &App, p: &str, ch: &str) -> Result<(), ApiError> {
    if let Some(bucket) = &app.bucket {
        bucket.ensure(p, ch).await.map_err(|e| {
            tracing::warn!("bucket: bringing {p}/{ch} back: {e:#}");
            err(StatusCode::SERVICE_UNAVAILABLE, crate::bucket::NOT_BACK)
        })?;
    }
    Ok(())
}

/// Pages of chapter `from` moved to chapter `to` (made when it doesn't exist): every file of each (raw, PSD, views,
/// caches, history), its notes and approvals; both chapters' hand order kept. Waits for no AI job on them. -> the pages.
pub async fn move_pages(app: &App, p: &str, from: &str, pages: &[String], to: &str) -> Result<Vec<String>, ApiError> {
    library::project(&app.cfg, p)?;
    chapter_name_ok(from)?;
    chapter_name_ok(to)?;
    if from == to {
        return Err(err(StatusCode::BAD_REQUEST, "las páginas ya están en ese capítulo"));
    }
    back_chapter(app, p, from).await?;
    back_chapter(app, p, to).await?;
    let dir = app.cfg.root.join(p);
    if !dir.join("raw").join(from).is_dir() {
        return Err(err(StatusCode::NOT_FOUND, format!("no existe el capítulo {from}")));
    }
    // (into a folder of chapters, not a chapter: refused)
    if library::project(&app.cfg, p)?.chapters.iter().any(|c| c.starts_with(&format!("{to}/"))) {
        return Err(err(StatusCode::CONFLICT, format!("{to} es una carpeta de capítulos")));
    }
    let mut names = vec![];
    for pg in pages {
        let name = library::resolve_page(&dir, from, pg).map_err(|e| err(StatusCode::NOT_FOUND, e))?;
        if names.contains(&name) {
            continue;
        }
        if !library::page_files(&dir, to, &name).is_empty() {
            return Err(err(StatusCode::CONFLICT, format!("{to} ya tiene una página {name}")));
        }
        not_busy_page(app, p, from, &name)?;
        names.push(name);
    }
    if names.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "ninguna página para mover"));
    }
    std::fs::create_dir_all(dir.join("raw").join(to)).map_err(anyhow::Error::from)?;
    for d in library::chapter_dirs(&dir, from) {
        let rel = d.strip_prefix(&dir).map_err(anyhow::Error::from)?.to_string_lossy().replace('\\', "/");
        let base = rel.strip_suffix(from).unwrap_or(&rel).to_string();
        let dest = dir.join(format!("{base}{to}"));
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let f = e.path();
            let stem = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let name = e.file_name().to_string_lossy().to_string();
            if names.iter().any(|n| *n == stem || (f.is_dir() && *n == name)) {
                std::fs::create_dir_all(&dest).map_err(anyhow::Error::from)?;
                std::fs::rename(&f, dest.join(&name)).map_err(anyhow::Error::from)?;
            }
        }
    }
    for n in &names {
        app.store.move_page(p, from, n, to)?;
    }
    // (the hand order: the moved ones out of the old chapter's, after the new one's own)
    let order = |ch: &str| dir.join("raw").join(ch).join(".order");
    let read = |ch: &str| std::fs::read(order(ch)).ok().and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok());
    if let Some(mut o) = read(from) {
        o.retain(|x| !names.contains(x));
        crate::store::write_atomic(&order(from), &serde_json::to_vec(&o).map_err(anyhow::Error::from)?)?;
    }
    let mut o = read(to).unwrap_or_default();
    o.extend(names.iter().filter(|n| !o.contains(n)).cloned().collect::<Vec<_>>());
    crate::store::write_atomic(&order(to), &serde_json::to_vec(&o).map_err(anyhow::Error::from)?)?;
    Ok(names)
}

#[derive(Deserialize)]
pub struct ChP {
    pub p: String,
    pub ch: String,
}

#[derive(Deserialize)]
pub struct MoveBody {
    pub pages: Vec<String>,
    pub to: String,
}

/// Pages moved to another chapter (or a new one), from the chapter's view.
async fn pages_move(State(app): S, who: Who, Query(q): Query<ChP>, Json(b): Json<MoveBody>) -> R {
    let to = b.to.trim().trim_matches('/').to_string();
    let moved = move_pages(&app, &q.p, &q.ch, &b.pages, &to).await?;
    announce(&app, &q.p, json!({"kind": "pages_moved", "chapter": q.ch, "to": to, "pages": moved, "by": who.0}));
    Ok(Json(json!({"ok": true, "moved": moved, "to": to})))
}

#[derive(Deserialize)]
pub struct SplitPart {
    pub name: String,
    /// The first and last page (any name `resolve_page` takes), or the pages themselves.
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub to: String,
    #[serde(default)]
    pub pages: Vec<String>,
}

#[derive(Deserialize)]
pub struct SplitBody {
    pub chapters: Vec<SplitPart>,
    /// Pages to the work's trash (a cover, an index).
    #[serde(default)]
    pub trash: Vec<String>,
}

/// A chapter split into others: each part's pages moved to its own chapter, `trash` to the work's trash; what no part
/// takes stays. -> per part its pages, the trashed, what stayed.
pub async fn split_chapter(app: &App, p: &str, ch: &str, b: &SplitBody) -> Result<Value, ApiError> {
    let dir = app.cfg.root.join(p);
    back_chapter(app, p, ch).await?;
    let all = library::list_pages(&dir, ch);
    if all.is_empty() {
        return Err(err(StatusCode::NOT_FOUND, format!("el capítulo {ch} no tiene páginas")));
    }
    let find = |pg: &str| library::resolve_page(&dir, ch, pg).map_err(|e| err(StatusCode::NOT_FOUND, e));
    // (every part read first: nothing moves when one is wrong)
    let mut plan: Vec<(String, Vec<String>)> = vec![];
    let mut taken = std::collections::HashSet::new();
    for part in &b.chapters {
        let name = part.name.trim().trim_matches('/').to_string();
        chapter_name_ok(&name)?;
        let pages = if part.pages.is_empty() {
            let (a, z) = (find(&part.from)?, find(&part.to)?);
            let (i, j) = (all.iter().position(|x| *x == a).unwrap_or(0), all.iter().position(|x| *x == z).unwrap_or(0));
            if j < i {
                return Err(err(StatusCode::BAD_REQUEST, format!("{name}: {} va antes de {}", part.to, part.from)));
            }
            all[i..=j].to_vec()
        } else {
            part.pages.iter().map(|x| find(x)).collect::<Result<Vec<_>, _>>()?
        };
        for x in &pages {
            if !taken.insert(x.clone()) {
                return Err(err(StatusCode::BAD_REQUEST, format!("la página {x} está en dos partes")));
            }
        }
        plan.push((name, pages));
    }
    let trash: Vec<String> = b.trash.iter().map(|x| find(x)).collect::<Result<_, _>>()?;
    if let Some(x) = trash.iter().find(|x| taken.contains(*x)) {
        return Err(err(StatusCode::BAD_REQUEST, format!("la página {x} está en una parte y en la papelera")));
    }
    not_busy(app, p, ch)?;
    let mut parts = vec![];
    for (name, pages) in &plan {
        let moved = move_pages(app, p, ch, pages, name).await?;
        parts.push(json!({"name": name, "pages": moved.len(), "first": moved.first(), "last": moved.last()}));
    }
    for x in &trash {
        trash_page(app, p, ch, x)?;
    }
    let left = library::list_pages(&dir, ch);
    Ok(json!({"ok": true, "chapters": parts, "trashed": trash.len(), "left": left.len(), "left_pages": left.iter().take(10).collect::<Vec<_>>()}))
}

/// A chapter split into others, from the chapter's view.
async fn chapter_split(State(app): S, who: Who, Query(q): Query<ChP>, Json(b): Json<SplitBody>) -> R {
    let v = split_chapter(&app, &q.p, &q.ch, &b).await?;
    announce(&app, &q.p, json!({"kind": "split", "chapter": q.ch, "by": who.0}));
    Ok(Json(v))
}
