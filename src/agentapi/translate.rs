//! The chapter translator's runs: the chapter's guion read off its raws and translated by one model call per page, all
//! at once (pipeline/psd/translate.py), each page written the moment its call ends, as a guion PUT writes it (its
//! checks, the live update everyone gets), then the coherence pass's changes as a second delivery. A run lives in
//! memory, as chapter runs do; its pages' state is read at once (`GET chapter/translate?run=`). For agents
//! (`/agent/v1/chapter/translate`) and the app (`/api/chapter/translate`); what people change of the translator's
//! words is learnt (translator.rs) and suggested for the work's Reglas (`translate/suggestions`).
//!
//! The glossary's review, two calls and no process left waiting: `review: true` runs the brief alone and ends with its
//! proposal laid against the work's glossary (glossreview.rs); `reviewed: <that run>` with the approved `glossary`
//! writes it into the rules by the rules form, then translates the pages with that brief, never asked again.
//! Each model call is charged the moment it returns, by its spend line on the work's scan's Capikoma balance (credits.rs),
//! the brief before a review too; once the balance is at or below zero no new call starts and the run says so.

use super::chapter::{chapter_pages, chosen, items_read, needs_change, order_written, page_in, read_them, RUN_KEPT_MS};
use super::*;
use crate::translator;
use std::collections::BTreeMap;

/// The translator's body; every field may be left out.
#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct TranslateBody {
    /// `all` (none), names apart by commas, `a..b`.
    pages: String,
    /// A page: from it to the chapter's end (with `pages`, those of them from it on).
    from: String,
    /// The guions to write; none: the work's languages. The raw's own language takes its words.
    langs: Vec<String>,
    /// `sonnet` (none), `deepseek`, `haiku`, `opus`, or a model id of theirs.
    model: String,
    /// `off` (DeepSeek only: no thinking), `low`, `medium`, `high`; none: the model's measured best.
    effort: String,
    /// The pages' calls at once (none: all of them).
    at_once: usize,
    /// A page's guion that has words is kept unless this says so.
    overwrite: bool,
    /// Only answer: nothing written (each page's `checks` as a write would say them).
    dry: bool,
    /// The coherence pass after the pages (none: yes).
    coherence: Option<bool>,
    /// Each page lettered as soon as its guion is written (type_auto, in every language written: fonts and tags like
    /// the raw), the clean left as it is.
    letter: bool,
    /// Only the brief: the run ends with the glossary's proposal to review (`review` in its answer); nothing written.
    review: bool,
    /// The brief reads the chapter's pages (downscaled, for the call only) besides their words.
    images: bool,
    /// The review run whose brief this run takes (never made again), with `glossary` approved.
    reviewed: Option<u64>,
    /// The table the person approved, written into the glossary before the pages (glossreview.rs `Reviewed`).
    glossary: Option<Vec<crate::glossreview::Reviewed>>,
}

/// Where a run's page stands.
const QUEUED: &str = "queued";
/// Its items (detect) are being read first.
const READING: &str = "reading";
const TRANSLATING: &str = "translating";
const WRITTEN: &str = "written";
const ADJUSTED: &str = "adjusted";
const FAILED: &str = "failed";
const KEPT: &str = "kept";
/// Not done: the run was stopped before it.
const STOPPED: &str = "stopped";

/// How long a run waits on a fresh chapter's reading with no page read before it goes on with what is read.
const READ_MOST: u64 = 300;

/// What a run costs us, measured end to end with the pages' items read (.bench/trq, tr3): a part every run pays (the brief,
/// the warm call, the coherence pass) and a part per page. Sonnet: 20 pages US$ 0.66, 2 pages US$ 0.118; DeepSeek: 20
/// pages US$ 0.05, 7 pages US$ 0.014. The price shown before a run is `credits::price` of this.
const SONNET_RUN_USD: f64 = 0.06;
const SONNET_PAGE_USD: f64 = 0.03;
const DEEPSEEK_RUN_USD: f64 = 0.001;
const DEEPSEEK_PAGE_USD: f64 = 0.0025;
/// Gemini 4 (OpenRouter): the best translation on the blind bench (9.13 against Sonnet's 8.80), about half Sonnet's price.
const GEMINI_RUN_USD: f64 = 0.03;
const GEMINI_PAGE_USD: f64 = 0.015;
/// Gemini 4's id at OpenRouter, as llmcall takes it.
pub(crate) const GEMINI: &str = "or:google/gemini-4-argon";

/// A run's estimated cost to us, `pages` translated by `model`.
fn estimate(model: &str, pages: usize) -> f64 {
    if pages == 0 {
        return 0.0;
    }
    let (run, each) = if model.starts_with("deepseek-") || model.starts_with("claude-haiku") {
        (DEEPSEEK_RUN_USD, DEEPSEEK_PAGE_USD)
    } else if model == GEMINI {
        (GEMINI_RUN_USD, GEMINI_PAGE_USD)
    } else if model.starts_with("claude-opus") {
        (SONNET_RUN_USD * 2.0, SONNET_PAGE_USD * 2.0)
    } else {
        (SONNET_RUN_USD, SONNET_PAGE_USD)
    };
    run + each * pages as f64
}

/// A translation running or ended: each page's row as it goes, then the whole's.
struct Run {
    id: u64,
    /// Who started it: an agent's token id, or `u:<person>`.
    owner: String,
    by: String,
    project: String,
    chapter: String,
    at: u64,
    model: String,
    brief: Option<String>,
    corrections: usize,
    context_from: Vec<String>,
    rows: BTreeMap<String, Value>,
    coherence: Option<Value>,
    end: Option<Value>,
    /// Detener: asked (the process is killed, what's written stays).
    stopped: bool,
    stop: Arc<tokio::sync::Notify>,
    /// What its calls were charged, as each returned.
    paid: Paid,
    /// The glossary's proposal (a review run, once its brief is back).
    review: Option<Value>,
    /// The review run whose brief this one took (approved by the person in the app, or by the agent).
    took: Option<u64>,
}

/// What a run's calls were charged, added up as each returns.
#[derive(Default, Clone)]
struct Paid {
    /// What they cost us.
    cost: f64,
    /// What the scan's balance was charged.
    charge: f64,
    /// The scan's balance after the last one.
    left: Option<f64>,
    scan: Option<String>,
    /// The balance is at or below zero: no new call starts.
    stop: bool,
}

impl Paid {
    /// A call that returned, `cost` to us, the scan's balance `left` after it.
    fn add(&mut self, cost: f64, left: f64) {
        self.cost += cost;
        self.charge += crate::credits::price(cost);
        self.left = Some(left);
        self.stop |= left <= 0.0;
    }

    /// As `tell_paid` and the mark read it.
    fn said(&self) -> Value {
        let mut v = json!({"cost": self.cost, "charge": self.charge, "can_go_on": !self.stop});
        if let Some(l) = self.left {
            v["left"] = json!(l);
        }
        if let Some(s) = &self.scan {
            v["scan"] = json!(s);
        }
        v
    }
}

fn runs() -> &'static Mutex<Vec<Run>> {
    static R: OnceLock<Mutex<Vec<Run>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

fn with_run<T>(id: u64, f: impl FnOnce(&mut Run) -> T) -> Option<T> {
    runs().lock().unwrap_or_else(|e| e.into_inner()).iter_mut().find(|r| r.id == id).map(f)
}

/// The models the translator takes: a name of ours, or an id of Claude's or DeepSeek's.
fn translator_model(said: &str) -> Option<String> {
    let m = said.trim();
    Some(match m {
        // (none said: Gemini 4, the best on the blind bench; DeepSeek, cheaper, left words in English and missed
        // meanings on SBR, «LA MOUNTAIN», 2026-11-18)
        "" | "gemini" => GEMINI.into(),
        "deepseek" => "deepseek-flash".into(),
        "haiku" => "claude-haiku-5-5".into(),
        "sonnet" | "claude" => "claude-sonnet-5-5".into(),
        "opus" => "claude-opus-5-5".into(),
        _ if (m.starts_with("claude-") || m.starts_with("deepseek-")) && m.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.') => m.into(),
        _ => return None,
    })
}

/// Each model's effort when none is asked, by the bench (.bench/tr2): the least that kept every check.
fn effort_for(model: &str) -> &'static str {
    if model.starts_with("deepseek-") {
        "off"
    } else {
        "low"
    }
}

/// The pages a translation takes: `pages` chosen, from `from` on. -> (those, what the chapter doesn't have).
fn translate_range(all: &[String], pages: &str, from: &str) -> (Vec<String>, Vec<String>) {
    let (mut got, mut unknown) = chosen(all, pages);
    if !from.trim().is_empty() {
        match all.iter().position(|p| p == from.trim()) {
            Some(at) => got.retain(|p| all.iter().position(|x| x == p).is_some_and(|i| i >= at)),
            None => unknown.push(from.trim().to_string()),
        }
    }
    (got, unknown)
}

/// The chapter's pages before the first one translated, per language, as they stand: the words lettered on the page
/// where they exist (they hold the person's edits), the guion where not. The translation goes on from them.
fn pages_before(app: &App, q: &Q, all: &[String], first: &str, langs: &[String]) -> Vec<Value> {
    let mut out = vec![];
    for pg in all.iter().take_while(|p| p.as_str() != first) {
        let Ok(page) = page_in(app, q, pg) else { continue };
        for l in langs {
            if let Some((text, lettered)) = crate::script::lettered_words(&page, l, &app.queue.live) {
                out.push(json!({"page": pg, "lang": l, "text": text, "from": if lettered { "lettered" } else { "guion" }}));
            }
        }
    }
    out
}

/// What a run would do: the chapter's pages, the model, the languages, each page's first row (queued, or kept with
/// why) and those to translate.
struct Planned {
    all: Vec<String>,
    model: String,
    effort: String,
    langs: Vec<String>,
    rows: BTreeMap<String, Value>,
    todo: Vec<String>,
}

fn plan(app: &App, q: &Q, b: &TranslateBody) -> Result<Planned, ApiError> {
    let all = chapter_pages(app, q)?;
    let (pages, unknown) = translate_range(&all, &b.pages, &b.from);
    if !unknown.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, format!("the chapter has no {}", unknown.join(", "))));
    }
    let model = translator_model(&b.model).ok_or_else(|| err(StatusCode::BAD_REQUEST, "model: sonnet, deepseek, haiku or opus (or a claude-…/deepseek-… id)"))?;
    // (Claude refusing the server's key: its models can't translate now, DeepSeek still can)
    if model.starts_with("claude-") {
        crate::aikey::claude_ok()?;
    }
    let effort = if b.effort.is_empty() { effort_for(&model).to_string() } else { b.effort.clone() };
    if !["off", "low", "medium", "high", "max"].contains(&effort.as_str()) {
        return Err(err(StatusCode::BAD_REQUEST, "effort: off, low, medium or high"));
    }
    let work = library::project(&app.cfg, &q.p)?;
    let langs = if b.langs.is_empty() { work.langs.clone() } else { b.langs.clone() };
    for l in &langs {
        library::safe_lang(l).map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    }
    if langs.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "langs: the guions to write"));
    }
    // (a page whose every guion asked already has words is left as it is, unless asked)
    let mut rows = BTreeMap::new();
    let mut todo = vec![];
    for pg in &pages {
        let page = page_in(app, q, pg)?;
        let had: Vec<&String> = langs.iter().filter(|l| !crate::script::load(&page, l).text.trim().is_empty()).collect();
        if !b.overwrite && had.len() == langs.len() {
            rows.insert(pg.clone(), json!({"page": pg, "state": KEPT, "kept": had, "said": "it already has a guion: kept (`overwrite: true` writes it anew)"}));
        } else {
            todo.push(pg.clone());
            rows.insert(pg.clone(), json!({"page": pg, "state": QUEUED}));
        }
    }
    Ok(Planned { all, model, effort, langs, rows, todo })
}

/// What a review leaves for the run that approves it (`<work>/.capikoma/translate/<ch>/review.json`): the brief made,
/// its names kept, the model, the languages, and the glossary's originals the review showed.
fn review_path(app: &App, project: &str, chapter: &str) -> std::path::PathBuf {
    mark_path(app, project, chapter).with_file_name("review.json")
}

/// The review `id` of this chapter as its run left it. -> None: another, or none.
fn review_of(app: &App, project: &str, chapter: &str, id: u64) -> Option<Value> {
    let v: Value = serde_json::from_slice(&std::fs::read(review_path(app, project, chapter)).ok()?).ok()?;
    (v["run"].as_u64() == Some(id)).then_some(v)
}

/// The work's base language: its rules', else its first.
fn base_lang(app: &App, project: &str) -> String {
    let work = app.cfg.root.join(project);
    let o = library::rules_obra(&work);
    o.get("idioma_base").and_then(|v| v.as_str()).map(str::to_string).or_else(|| o.get("idiomas").and_then(|v| v.as_sequence()).and_then(|a| a.first()).and_then(|v| v.as_str()).map(str::to_string)).unwrap_or_else(|| "es".into())
}

/// The approved table written into the work's glossary by the rules form, against the glossary as it is now (a term
/// someone added meanwhile stays). -> Ok, or the refusal by the table's rows (`{ok: false, problems: [{row, field, error}]}`).
fn write_reviewed(app: &App, q: &Q, review: &Value, table: &[crate::glossreview::Reviewed]) -> Result<Result<(), Value>, ApiError> {
    let (path, _, _) = rules_of(app, &q.p)?;
    let langs: Vec<String> = review["langs"].as_array().into_iter().flatten().filter_map(|l| l.as_str().map(str::to_string)).collect();
    let shown: Vec<String> = review["shown"].as_array().into_iter().flatten().filter_map(|l| l.as_str().map(str::to_string)).collect();
    let base = base_lang(app, &q.p);
    let _one = crate::rulesform::WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let now = crate::rulesform::values(&text).map_err(|e| err(StatusCode::CONFLICT, format!("rules.yaml no se puede leer: {e}")))?;
    let (glosario, from) = crate::glossreview::apply(&now["glosario"], &shown, table, &langs, &base);
    if glosario == now["glosario"] || (glosario.as_array().is_some_and(Vec::is_empty) && now["glosario"].is_null()) {
        return Ok(Ok(()));
    }
    let change = crate::rulesform::Change { path: "glosario".into(), was: now["glosario"].clone(), now: glosario };
    match crate::rulesform::form_save(&text, &[change])? {
        Ok((text, _)) => {
            crate::store::write_atomic(&path, text.as_bytes())?;
            Ok(Ok(()))
        }
        Err(refused) => Ok(Err(json!({"ok": false, "problems": crate::glossreview::problems_by_row(&refused, &from)}))),
    }
}

/// A run started: the pages chosen, those to keep, the items read, the context gathered, the translator's process on
/// its way (`review`: the brief alone; `reviewed`: that review's brief taken, the approved glossary already written).
/// -> the run's id.
#[cfg(test)]
async fn start(app: &Arc<App>, q: &Q, b: TranslateBody, user: Option<u64>, who: &str, owner: String) -> Result<u64, ApiError> {
    start_paid(app, q, b, user, who, owner, None).await
}

/// `start` with the payer already checked (`pre`: the approve path checks it before writing the glossary).
async fn start_paid(app: &Arc<App>, q: &Q, b: TranslateBody, user: Option<u64>, who: &str, owner: String, pre: Option<crate::credits::Payer>) -> Result<u64, ApiError> {
    let asked = std::time::Instant::now();
    let Planned { all, mut model, effort, langs, rows, todo } = plan(app, q, &b)?;
    // (pages whose guion was there already are lettered too where they have no texts: a run cut by a restart had
    // written their guion and lettered nothing)
    if b.letter && !b.dry && !b.review {
        for (pg, row) in rows.iter().filter(|(_, r)| r["state"] == KEPT) {
            letter_page(app, &q.p, &q.ch, pg, row["kept"].as_array().into_iter().flatten().filter_map(|l| l.as_str().map(str::to_string)).collect(), false);
        }
    }
    // (the run that approves a review takes its brief, its model and, while it lasts, its authorisation)
    let given = match b.reviewed {
        Some(rid) => {
            let rv = review_of(app, &q.p, &q.ch, rid).ok_or_else(|| err(StatusCode::CONFLICT, "la lectura del capítulo ya no está en el servidor: vuelve a traducir"))?;
            model = rv["model"].as_str().unwrap_or(&model).to_string();
            Some((rid, json!({"text": rv["brief"], "keep": rv["keep"]})))
        }
        None => None,
    };
    // (the start rule here, each call charged as it returns; what the estimate says isn't compared with anything)
    let pay = if todo.is_empty() {
        None
    } else {
        crate::projectcfg::paid_ok(app, &q.p)?;
        Some(match pre {
            Some(p) => p,
            None => crate::api::pay::start(app, user, who, &q.p)?,
        })
    };
    // (two runs asked in the same millisecond each get their own id)
    static LAST: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
    let id = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        *last = (*last + 1).max(now_ms());
        *last
    };
    let by = translator::by_of(&model);
    runs().lock().unwrap_or_else(|e| e.into_inner()).push(Run {
        id,
        owner,
        by: by.clone(),
        project: q.p.clone(),
        chapter: q.ch.clone(),
        at: now_ms(),
        model: model.clone(),
        brief: None,
        corrections: 0,
        context_from: vec![],
        rows: if b.review { BTreeMap::new() } else { rows },
        coherence: None,
        end: None,
        stopped: false,
        stop: Default::default(),
        paid: Paid { scan: pay.as_ref().map(|p| p.scan_name.clone()), ..Default::default() },
        review: None,
        took: b.reviewed,
    });
    if todo.is_empty() {
        finish(id, json!({"secs": 0, "usd": 0, "charge": 0, "said": "nothing to translate"}));
        return Ok(id);
    }
    mark(app, &q.p, &q.ch, id, false, None);
    let (app, q) = (app.clone(), q.clone());
    tokio::spawn(async move {
        // (the whole chapter's items: each call reads every page's words around its own)
        let unread = |app: &App| -> Vec<String> { all.iter().filter(|pg| page_in(app, &q, pg).is_ok_and(|p| !order_written(&p))).cloned().collect() };
        let first = unread(&app);
        if !first.is_empty() {
            for pg in todo.iter().filter(|p| first.contains(p) && !b.review) {
                set_row(id, pg, json!({"page": pg, "state": READING}));
            }
            read_them(&app, &q.p, &q.ch, first.clone()).await;
            // (a fresh chapter's pages are read a few at a time: the run waits for them as long as the reading goes on,
            // a volume of 200 pages too; it holds no call. Stuck READ_MOST seconds with none read: what's read goes on)
            let mut left = first.len();
            let mut moved = std::time::Instant::now();
            loop {
                let now = unread(&app);
                if now.is_empty() || with_run(id, |r| r.stopped).unwrap_or(true) {
                    break;
                }
                if now.len() < left {
                    left = now.len();
                    moved = std::time::Instant::now();
                    // (the ones read leave «reading»)
                    for pg in todo.iter().filter(|p| first.contains(p) && !now.contains(p) && !b.review) {
                        set_row(id, pg, json!({"page": pg, "state": QUEUED}));
                    }
                }
                if moved.elapsed() > std::time::Duration::from_secs(READ_MOST) {
                    tracing::warn!("translate: {} pages of {}/{} still unread after {READ_MOST} s with none read", now.len(), q.p, q.ch);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            }
        }
        // (two halves side by side, three processes each: the first page waits on this)
        let (one, two) = all.split_at(all.len() / 2);
        let (one, two) = tokio::join!(items_read(&app, &q.p, &q.ch, one), items_read(&app, &q.p, &q.ch, two));
        let items: BTreeMap<String, Value> = one.into_iter().chain(two).map(|(k, v)| (k, v["items"].clone())).collect();
        let mut todo = todo;
        if !b.review {
            for pg in todo.iter().filter(|p| items.get(*p).is_none_or(Value::is_null)) {
                set_row(id, pg, json!({"page": pg, "state": FAILED, "error": "its items couldn't be read (detect): the reading stopped advancing; ask chapter/translate again for this page"}));
            }
        }
        todo.retain(|p| items.get(p).is_some_and(|v| !v.is_null()));
        if todo.is_empty() {
            return ended_early(&app, &q.p, &q.ch, id, json!({"error": "no page's items could be read"})).await;
        }
        let tags: Vec<Value> = crate::script::tags(&app.cfg.root.join(&q.p)).into_iter().map(|t| json!({"name": t.name, "role": t.role})).collect();
        let before = todo.first().map(|f| pages_before(&app, &q, &all, f, &langs)).unwrap_or_default();
        let words: String = items.values().flat_map(|v| v.as_array().cloned().unwrap_or_default()).filter_map(|it| it["text"].as_str().map(str::to_string)).collect::<Vec<_>>().join("\n");
        let corrections = translator::relevant(&app.cfg.root.join(&q.p), &langs, &words);
        let mut from: Vec<String> = before.iter().filter_map(|v| v["page"].as_str().map(str::to_string)).collect();
        from.dedup();
        with_run(id, |r| {
            r.corrections = corrections.len();
            r.context_from = from;
        });
        if with_run(id, |r| r.stopped).unwrap_or(true) {
            stopped_rows(id);
            return ended_early(&app, &q.p, &q.ch, id, json!({"stopped": true, "usd": 0, "charge": 0})).await;
        }
        let mut req = json!({"run": id.to_string(), "project": q.p, "ch": q.ch, "pages": todo, "all": all, "items": items, "tags": tags, "langs": langs, "before": before,
            "corrections": corrections, "model": model, "effort": effort, "coherence": b.coherence.unwrap_or(true),
            "at_once": if b.at_once == 0 { todo.len().max(1) } else { b.at_once }, "halt": halt_path(id), "images": b.images, "only_brief": b.review});
        if let Some((_, brief)) = &given {
            req["given_brief"] = brief.clone();
        }
        let pages: Vec<(String, String)> = all.iter().map(|pg| (pg.clone(), items.get(pg).and_then(Value::as_array).into_iter().flatten().filter_map(|it| it["text"].as_str()).collect::<Vec<_>>().join(" "))).collect();
        let review = b.review.then(|| ReviewAsked { langs: langs.clone(), pages });
        run(app, q.p.clone(), q.ch.clone(), id, req, by, b.overwrite, b.dry, b.letter, asked, review, pay).await;
    });
    Ok(id)
}

/// What a review run needs at its end to lay the proposal against the glossary.
struct ReviewAsked {
    langs: Vec<String>,
    /// Each page's words, in order: where a term first shows.
    pages: Vec<(String, String)>,
}

/// The file whose presence tells the translator no new call starts (the scan's balance ran out).
fn halt_path(id: u64) -> String {
    std::env::temp_dir().join(format!("capikoma-translate-halt-{id}")).to_string_lossy().into_owned()
}

/// A review's brief back: its terms laid against the glossary, the record the approving run reads written. -> the
/// proposal as the app shows it: {rows, langs, brief, charge, usd}.
fn review_ready(app: &App, project: &str, chapter: &str, id: u64, model: &str, asked: &ReviewAsked, said: &Value) -> Value {
    let (_, _, rules) = rules_of(app, project).unwrap_or_default();
    let base = base_lang(app, project);
    let terms: Vec<Value> = said["terms"].as_array().cloned().unwrap_or_default();
    let rows = crate::glossreview::rows(&rules["glosario"], &terms, &asked.langs, &base, crate::glossreview::first_seen(&asked.pages));
    let shown: Vec<Value> = rows.iter().filter(|r| r["kind"] != crate::glossreview::NEW).map(|r| r["original"].clone()).collect();
    let record = json!({"run": id, "at": now_ms(), "model": model, "langs": asked.langs, "brief": said["text"], "keep": said["keep"], "shown": shown});
    let path = review_path(app, project, chapter);
    let put = || -> anyhow::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        write_atomic(&path, record.to_string().as_bytes())
    };
    if let Err(e) = put() {
        tracing::warn!("translator: the review of {project}/{chapter}: {e}");
    }
    json!({"rows": rows, "langs": asked.langs, "base": base, "images": said["images"]})
}

fn set_row(id: u64, pg: &str, row: Value) {
    with_run(id, |r| {
        r.rows.insert(pg.to_string(), row);
    });
}

/// The pages not done yet, once the run is stopped.
fn stopped_rows(id: u64) {
    with_run(id, |r| {
        for row in r.rows.values_mut().filter(|v| v["state"] == QUEUED || v["state"] == READING || v["state"] == TRANSLATING) {
            row["state"] = json!(STOPPED);
        }
    });
}

/// A run that ended before any model call: nothing charged, its mark said ended.
async fn ended_early(app: &Arc<App>, project: &str, chapter: &str, id: u64, end: Value) {
    mark(app, project, chapter, id, true, None);
    finish(id, end);
}

/// Where a chapter's last run is said on disk (`<work>/.capikoma/translate/<ch>/run.json`): a run lives in memory, so after
/// a restart this is how the app is told its run was cut, not that it never was.
fn mark_path(app: &App, project: &str, chapter: &str) -> std::path::PathBuf {
    app.cfg.root.join(project).join(".capikoma").join("translate").join(chapter).join("run.json")
}

fn mark(app: &App, project: &str, chapter: &str, id: u64, ended: bool, paid: Option<&Value>) {
    let p = mark_path(app, project, chapter);
    let put = || -> anyhow::Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut m = json!({"run": id, "ended": ended});
        if let Some(paid) = paid {
            m["paid"] = paid.clone();
        }
        write_atomic(&p, m.to_string().as_bytes())
    };
    if let Err(e) = put() {
        tracing::warn!("translator: run mark of {project}/{chapter}: {e}");
    }
}

/// A run this server doesn't hold: said plainly when the chapter's mark knows it (cut by a restart, or ended before it).
fn lost(app: &App, q: &Q, id: Option<u64>) -> Option<Value> {
    let m: Value = serde_json::from_slice(&std::fs::read(mark_path(app, &q.p, &q.ch)).ok()?).ok()?;
    let run = m["run"].as_u64()?;
    if id.is_some_and(|i| i != run) {
        return None;
    }
    let mut end = if m["ended"].as_bool() == Some(true) && m["cut"].as_bool() != Some(true) {
        json!({"said": "it ended before the server restarted"})
    } else {
        json!({"error": "the server restarted during the run: the pages written are kept, those not done yet aren't", "restarted": true})
    };
    // (each call it made was charged as it returned: the mark says the total, or, cut by a restart, its spend lines)
    let paid = if m["paid"].is_object() {
        m["paid"].clone()
    } else {
        let (cost, charge) = crate::api::pay::run_paid(app, &q.p, run);
        json!({"cost": cost, "charge": charge})
    };
    tell_paid(&mut end, &paid);
    Some(json!({"run": run, "lost": true, "pages": [], "end": end}))
}

/// A run's charge in its end, as the app and agents read it: `charge` (what the scan's Capikoma balance was charged),
/// `left` (the balance after), `usd` (what it cost us), `scan`, `out_of_balance` (the balance ran out: no new call started).
fn tell_paid(end: &mut Value, paid: &Value) {
    end["usd"] = json!(paid["cost"].as_f64().unwrap_or(0.0));
    end["charge"] = json!(paid["charge"].as_f64().unwrap_or(0.0));
    if let Some(l) = paid["left"].as_f64() {
        end["left"] = json!(l);
    }
    if let Some(s) = paid["scan"].as_str().filter(|s| !s.is_empty()) {
        end["scan"] = json!(s);
    }
    if paid["can_go_on"] == false {
        end["out_of_balance"] = json!(true);
    }
}

fn finish(id: u64, end: Value) {
    let mut all = runs().lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|r| r.id == id || now_ms().saturating_sub(r.at) < RUN_KEPT_MS);
    if let Some(r) = all.iter_mut().find(|r| r.id == id) {
        r.end = Some(end);
    }
}

/// A page's guion set in its balloons in `langs` (type_auto), queued as its own job: in the languages it has no texts
/// in yet, or in all of them when its guion was just written (`written`: type_auto letters again only the texts whose
/// words changed, the owner's sbr c5 p026 kept the old "LA MOUNTAIN" after a translation done again). Only the
/// texts: Traducir con IA translates and letters whatever the clean's state (the owner, 2026-11-18); the clean is its
/// own step.
fn letter_page(app: &App, project: &str, chapter: &str, pg: &str, langs: Vec<String>, written: bool) {
    let Ok(page) = Page::new(&app.cfg, project, chapter, pg) else { return };
    for lang in langs.into_iter().filter(|l| written || !has_texts(&page, l)) {
        let calls = json!([{"name": "type_auto", "input": {"lang": lang}}]);
        app.queue.push_for(&page, vec![crate::jobs::Step::Edit(json!([{"op": "ai_tools", "calls": calls}]))], "ai", None);
    }
}

/// Whether a page has texts in `lang` already (its layers' cache, rebuilt at each save).
fn has_texts(page: &Page, lang: &str) -> bool {
    let v: Value = std::fs::read(page.layers_cache()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    v["groups"][format!("lang_{lang}")]["children"].as_array().is_some_and(|c| !c.is_empty())
}

/// A run's answer now: each page's state (queued, translating, written, adjusted, kept, failed with why), the brief,
/// the coherence pass, the end. -> (it, whether it ended).
fn said(id: u64) -> Option<(Value, bool)> {
    let all = runs().lock().unwrap_or_else(|e| e.into_inner());
    let r = all.iter().find(|r| r.id == id)?;
    let count = |s: &str| r.rows.values().filter(|v| v["state"] == s).count();
    let done = count(WRITTEN) + count(ADJUSTED) + count(FAILED) + count(KEPT);
    let mut v = json!({"run": r.id, "by": r.by, "model": r.model, "pages": r.rows.values().collect::<Vec<_>>(), "done": done,
        "states": {QUEUED: count(QUEUED), READING: count(READING), TRANSLATING: count(TRANSLATING), WRITTEN: count(WRITTEN), ADJUSTED: count(ADJUSTED), FAILED: count(FAILED), KEPT: count(KEPT)},
        "context_from": r.context_from, "corrections_used": r.corrections});
    if let Some(b) = &r.brief {
        v["brief"] = json!(b);
    }
    if let Some(c) = &r.coherence {
        v["coherence"] = c.clone();
    }
    if let Some(rv) = &r.review {
        // (what reading the chapter already cost the person, said in the review)
        v["review"] = rv.clone();
        v["review"]["charge"] = json!(r.paid.charge);
    }
    match &r.end {
        Some(e) => v["end"] = e.clone(),
        None => v["said"] = json!(format!("{done} of {} pages done; the rest goes on: GET chapter/translate?run={}&wait=85", r.rows.len(), r.id)),
    }
    Some((v, r.end.is_some()))
}

/// The translator's process, a page written as its line comes and each call charged as its `spent` line comes (the
/// translator wrote its spend line first: that's the charge; once the balance is at or below zero the halt file stops
/// new calls). `review`: the brief alone, laid against the glossary.
#[allow(clippy::too_many_arguments)]
async fn run(app: Arc<App>, project: String, chapter: String, id: u64, req: Value, by: String, overwrite: bool, dry: bool, letter: bool, asked: std::time::Instant, review: Option<ReviewAsked>, pay: Option<crate::credits::Payer>) {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let secs = |t: std::time::Instant| (t.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    // (the items read and the context gathered before the translator starts)
    let prep = secs(asked);
    let tools = &app.cfg.tools;
    let script = app.cfg.tool(&tools.page).with_file_name("translate.py");
    let halt = halt_path(id);
    let child = tokio::process::Command::new(&tools.python)
        .arg(&script)
        .env("CAPIKOMA_ROOT", &app.cfg.root)
        .env("CAPIKOMA_WALLET", pay.as_ref().map(|p| p.wallet.as_str()).unwrap_or(""))
        .env("CAPIKOMA_PAYER", pay.as_ref().map(|p| p.who.as_str()).unwrap_or(""))
        .current_dir(&tools.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return ended_early(&app, &project, &chapter, id, json!({"error": format!("the translator didn't start: {e}")})).await,
    };
    if let Some(mut si) = child.stdin.take() {
        let _ = si.write_all(req.to_string().as_bytes()).await;
    }
    let mut lines = tokio::io::BufReader::new(child.stdout.take().expect("stdout")).lines();
    let mut end = None;
    let mut brief_said = None;
    // (what each page's guion was when the translator wrote it: the coherence pass only changes a page nobody touched since)
    let mut versions: BTreeMap<(String, String), u64> = BTreeMap::new();
    let read = async {
        while let Ok(Some(line)) = lines.next_line().await {
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            if let Some(spent) = v.get("spent") {
                // (a call that returned: its spend line is the charge, whatever its answer was worth)
                let cost = crate::api::line_usd(&app, spent);
                let left = pay.as_ref().map_or(f64::MAX, |p| crate::api::credits_left(&app, &p.wallet));
                if with_run(id, |r| {
                    r.paid.add(cost, left);
                    r.paid.stop
                }) == Some(true)
                {
                    let _ = std::fs::write(&halt, b"");
                }
            } else if let Some(e) = v.get("end") {
                end = Some(e.clone());
            } else if let Some(b) = v.get("brief") {
                with_run(id, |r| r.brief = b.as_str().map(str::to_string));
                brief_said = Some(v.clone());
            } else if let Some(pg) = v.get("started").and_then(Value::as_str) {
                set_row(id, pg, json!({"page": pg, "state": TRANSLATING}));
            } else if let Some(c) = v.get("coherence") {
                with_run(id, |r| r.coherence = Some(c.clone()));
            } else if let Some(pg) = v["page"].as_str().map(str::to_string) {
                let second = v["pass"] == "coherence";
                let mut row = write_translated(&app, &project, &chapter, &pg, &v, &by, overwrite || second, dry, second.then_some(&versions));
                if !second {
                    for (lang, ver) in row["versions"].as_object().into_iter().flatten() {
                        versions.insert((pg.clone(), lang.clone()), ver.as_u64().unwrap_or(0));
                    }
                }
                if let Some(o) = row.as_object_mut() {
                    o.remove("versions");
                }
                with_run(id, |r| {
                    if second {
                        // (the first delivery's row stays, with what the second changed)
                        if let Some(was) = r.rows.get_mut(&pg) {
                            was["state"] = row["state"].clone();
                            was["coherence"] = json!({"changed": v["changed"], "written": row["written"], "kept": row["kept"]});
                            for lang in row["entries"].as_object().into_iter().flatten() {
                                was["entries"][lang.0] = lang.1.clone();
                            }
                        }
                    } else {
                        r.rows.insert(pg.clone(), row.clone());
                    }
                });
                if letter && !second && !dry && row["state"] == WRITTEN {
                    letter_page(&app, &project, &chapter, &pg, row["entries"].as_object().into_iter().flatten().map(|(l, _)| l.clone()).collect(), true);
                }
            }
        }
    };
    // (a whole chapter's calls take a minute or two; past this something is stuck)
    let stop = with_run(id, |r| r.stop.clone()).unwrap_or_default();
    let (timed_out, stopped) = tokio::select! {
        r = tokio::time::timeout(std::time::Duration::from_secs(900), read) => (r.is_err(), false),
        _ = stop.notified() => (false, true),
    };
    if stopped {
        let _ = child.start_kill();
        stopped_rows(id);
    }
    let out = child.wait_with_output().await;
    let _ = std::fs::remove_file(&halt);
    let end = if stopped { Some(json!({"stopped": true})) } else { end };
    let mut end = end.unwrap_or_else(|| {
        let why = out.as_ref().ok().map(|o| String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("").to_string()).unwrap_or_default();
        json!({"error": if timed_out { "the translator took past 15 minutes".to_string() } else { format!("the translator stopped: {why}") }})
    });
    end["prep_secs"] = json!(prep);
    end["wall_secs"] = json!(secs(asked));
    let paid = with_run(id, |r| r.paid.said()).unwrap_or_else(|| json!({}));
    tell_paid(&mut end, &paid);
    if paid["can_go_on"] == false {
        end["halted"] = json!(true);
    }
    mark(&app, &project, &chapter, id, true, Some(&paid));
    if let Some(asked) = &review {
        match &brief_said {
            Some(said) if said["error"].is_null() && end["error"].is_null() && !stopped => {
                let model = with_run(id, |r| r.model.clone()).unwrap_or_default();
                let proposal = review_ready(&app, &project, &chapter, id, &model, asked, said);
                with_run(id, |r| r.review = Some(proposal));
                end["review"] = json!(true);
            }
            Some(said) if !said["error"].is_null() => end["error"] = json!(format!("the brief failed: {}", said["error"].as_str().unwrap_or(""))),
            _ => {}
        }
    }
    // (a page still waiting when the process ended never came back)
    with_run(id, |r| {
        for row in r.rows.values_mut().filter(|v| v["state"] == QUEUED || v["state"] == READING || v["state"] == TRANSLATING) {
            row["state"] = json!(FAILED);
            row["error"] = json!("the translator ended before this page");
        }
    });
    finish(id, end);
}

/// A page's answer from the translator written into its guions (those asked that have no words, all with
/// `overwrite`), as a `PUT script` writes them; what the translator wrote is remembered to learn from its corrections.
/// The coherence pass's (`second`: the versions the first wrote) only where nobody wrote since. -> the page's row:
/// state, what was written and kept, its entries, the raw's language, cost, time, what a write says needs a change.
#[allow(clippy::too_many_arguments)]
fn write_translated(app: &App, project: &str, chapter: &str, pg: &str, v: &Value, by: &str, overwrite: bool, dry: bool, second: Option<&BTreeMap<(String, String), u64>>) -> Value {
    let mut row = json!({"page": pg, "state": if second.is_some() { ADJUSTED } else { WRITTEN }});
    if let Some(e) = v.get("error") {
        row["state"] = json!(FAILED);
        row["error"] = e.clone();
        return row;
    }
    for k in ["source_lang", "secs", "usd", "tries", "missing", "empty", "asked_again", "doubts"] {
        if !v[k].is_null() {
            row[k] = v[k].clone();
        }
    }
    let Ok(page) = Page::new(&app.cfg, project, chapter, pg) else {
        row["state"] = json!(FAILED);
        row["error"] = json!("no such page");
        return row;
    };
    let (mut written, mut kept, mut checks, mut versions) = (vec![], vec![], serde_json::Map::new(), serde_json::Map::new());
    for (lang, out) in v["langs"].as_object().into_iter().flatten() {
        let entries: Vec<Value> = out["entries"].as_array().cloned().unwrap_or_default();
        row["entries"][lang] = json!(entries.iter().map(|e| json!({"n": e["n"], "tag": e["tag"], "text": e["text"]})).collect::<Vec<_>>());
        let now = crate::script::load(&page, lang);
        let theirs = match second {
            Some(vs) => vs.get(&(pg.to_string(), lang.clone())).is_none_or(|ver| *ver != now.version),
            None => !now.text.trim().is_empty() && !overwrite,
        };
        if theirs {
            kept.push(lang.clone());
            continue;
        }
        // (each entry's item beside its words: the text never says them)
        let text = out["text"].as_str().unwrap_or("").to_string();
        let names: Vec<String> = crate::script::tags(&page.dir).into_iter().map(|t| t.name).collect();
        // (one per entry, else none: words the guion reads otherwise, a line starting `#`, keep a write from being refused)
        let pins = serde_json::from_value::<Option<Vec<Option<u64>>>>(out["pins"].clone()).ok().flatten().filter(|p| p.len() == crate::script::entry_count(&text, &names));
        let body = crate::projectcfg::ScriptBody { text: Some(text), pins, dry, ..Default::default() };
        match crate::projectcfg::script_write(app, &page, lang, body, by) {
            Ok(Json(w)) => {
                written.push(lang.clone());
                if let Some(c) = needs_change(&w) {
                    checks.insert(lang.clone(), c);
                }
                if !dry {
                    let s = crate::script::load(&page, lang);
                    versions.insert(lang.clone(), json!(s.version));
                    if let Err(e) = translator::remember(&page, lang, &s, &entries, by) {
                        tracing::warn!("translator {}: {e}", page.key());
                    }
                }
            }
            Err(e) => {
                checks.insert(lang.clone(), json!({"error": e.1}));
            }
        }
    }
    row[if dry { "would_write" } else { "written" }] = json!(written);
    if !kept.is_empty() {
        row["kept"] = json!(kept);
        if written.is_empty() && second.is_none() {
            row["state"] = json!(KEPT);
        }
    }
    if !checks.is_empty() {
        row["checks"] = Value::Object(checks);
    }
    row["versions"] = Value::Object(versions);
    row
}

#[derive(Deserialize, Default)]
pub(crate) struct RunQ {
    /// Seconds to wait for the end (at most 85).
    #[serde(default)]
    wait: u64,
    /// The run; none: the chapter's last one.
    #[serde(default)]
    run: Option<u64>,
    /// A review run: the run that took its brief (its person approved it in the app), once there is one.
    #[serde(default)]
    review: Option<u64>,
}

async fn answer(app: &App, q: &Q, w: &RunQ, owner: Option<&str>) -> R {
    if let (Some(rid), None) = (w.review, w.run) {
        // (an agent waiting on its person's approval in the app: the run that took that review, when it starts)
        let until = std::time::Instant::now() + std::time::Duration::from_secs(w.wait.min(CALL_WAIT));
        loop {
            let took = runs().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| r.took == Some(rid)).map(|r| r.id);
            if let Some(id) = took {
                return Box::pin(answer(app, q, &RunQ { wait: w.wait, run: Some(id), review: None }, owner)).await;
            }
            if std::time::Instant::now() >= until {
                return Ok(Json(json!({"state": "waiting_review", "review": rid, "said": "your person hasn't approved the glossary in the app yet: go on with what doesn't need the guion, then GET chapter/translate?review=… again"})));
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }
    let id = w.run.or_else(|| {
        let all = runs().lock().unwrap_or_else(|e| e.into_inner());
        let mine = all.iter().rev().find(|r| owner.is_some_and(|o| r.owner == o) && r.project == q.p && r.chapter == q.ch);
        mine.or_else(|| all.iter().rev().find(|r| r.project == q.p && r.chapter == q.ch)).map(|r| r.id)
    });
    let Some(id) = id else {
        return lost(app, q, None).map(Json).ok_or_else(|| err(StatusCode::NOT_FOUND, "no translation of this chapter is known here"));
    };
    let until = std::time::Instant::now() + std::time::Duration::from_secs(w.wait.min(CALL_WAIT));
    loop {
        let Some((v, ended)) = said(id) else {
            return lost(app, q, Some(id)).map(Json).ok_or_else(|| err(StatusCode::NOT_FOUND, format!("no translation {id}")));
        };
        if ended || std::time::Instant::now() >= until {
            return Ok(Json(v));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

/// `POST /agent/v1/chapter/translate`: a run started; answers when all is written or at `CALL_WAIT`, then `GET` says the rest.
pub(super) async fn post(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<TranslateBody>) -> R {
    // (Traducir con IA is paid: a token with no «Gastar créditos» never spends its scan's balance, though it may write texts)
    if !t.may(crate::agentperms::Perm::Spend) {
        return Err(err(StatusCode::FORBIDDEN, format!("the token «{}» can't spend credits: Traducir con IA is paid from the scan's balance. Your person turns «Gastar créditos» on for this token in the Capikoma app (Configuración, API para agentes), or translate the pages yourself and write the guion with PUT chapter/script", t.name)));
    }
    // (an agent spends from the work's scan's balance as its person may; the password's token as the password)
    let u = person(&app, &t).map_err(|e| err(StatusCode::FORBIDDEN, e))?;
    let who = u.as_ref().map(|u| u.handle()).unwrap_or_else(|| format!("agente:{}", t.name));
    let id = match begin(&app, &q, b, u.map(|u| u.id), &who, t.id.clone()).await? {
        Ok(id) => id,
        Err(refused) => return Ok(Json(refused)),
    };
    answer(&app, &q, &RunQ { wait: job_wait().as_secs(), run: Some(id), review: None }, None).await
}

/// A run asked: the approved glossary written first when it approves a review (refused by the rules form: said by the
/// table's rows, nothing started), then started. -> its id, or the refusal.
async fn begin(app: &Arc<App>, q: &Q, b: TranslateBody, user: Option<u64>, who: &str, owner: String) -> Result<Result<u64, Value>, ApiError> {
    let mut pre = None;
    if let Some(rid) = b.reviewed {
        let rv = review_of(app, &q.p, &q.ch, rid).ok_or_else(|| err(StatusCode::CONFLICT, "la lectura del capítulo ya no está en el servidor: vuelve a traducir"))?;
        if let Some(table) = &b.glossary {
            // (checked before the glossary is written: refused, the work's glossary stays as it was)
            if !plan(app, q, &b)?.todo.is_empty() {
                crate::projectcfg::paid_ok(app, &q.p)?;
                pre = Some(crate::api::pay::start(app, user, who, &q.p)?);
            }
            if let Err(refused) = write_reviewed(app, q, &rv, table)? {
                return Ok(Err(refused));
            }
        }
    }
    Ok(Ok(start_paid(app, q, b, user, who, owner, pre).await?))
}

/// `GET /agent/v1/chapter/translate?run=&wait=`: a run where it stands; none: this token's last in the chapter, else anyone's.
pub(super) async fn get_run(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(w): Query<RunQ>) -> R {
    answer(&app, &q, &w, Some(&t.id)).await
}

/// `POST /api/chapter/translate` (the app's button): a run started, answered at once with each page queued.
pub(crate) async fn app_post(State(app): S, who: crate::api::Who, access: crate::api::Access, Query(q): Query<Q>, Json(b): Json<TranslateBody>) -> R {
    library::safe_rel(&q.ch)?;
    let id = match begin(&app, &q, b, access.user, &who.0, format!("u:{}", who.0)).await? {
        Ok(id) => id,
        Err(refused) => return Ok(Json(refused)),
    };
    answer(&app, &q, &RunQ { wait: 0, run: Some(id), review: None }, None).await
}

/// `GET /api/chapter/translate?run=&wait=`: as the agents'; none: the chapter's last run, whoever started it.
pub(crate) async fn app_get(State(app): S, who: crate::api::Who, Query(q): Query<Q>, Query(w): Query<RunQ>) -> R {
    answer(&app, &q, &w, Some(&format!("u:{}", who.0))).await
}

/// `GET /api/chapter/translate/price?p=&ch=` with the body's fields as the query (`langs` apart by commas): what a run
/// would do and cost before it starts. -> {model, pages (to translate), kept, first (the first of them), charge (the
/// estimate, `credits::price` of the measured averages), suggestions (how many the corrections make)}.
pub(crate) async fn app_price(State(app): S, Query(q): Query<Q>, Query(b): Query<PriceQ>) -> R {
    library::safe_rel(&q.ch)?;
    let body = TranslateBody { pages: b.pages, from: b.from, langs: b.langs.split(',').map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect(), model: b.model, overwrite: b.overwrite, ..Default::default() };
    let p = plan(&app, &q, &body)?;
    let charge = crate::credits::price(estimate(&p.model, p.todo.len()));
    let (_, _, rules) = rules_of(&app, &q.p)?;
    let suggestions = translator::suggestions(&app.cfg.root.join(&q.p), &rules).len();
    Ok(Json(json!({"model": p.model, "langs": p.langs, "pages": p.todo.len(), "kept": p.rows.len() - p.todo.len(), "first": p.todo.first(),
        "charge": charge, "suggestions": suggestions})))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(crate) struct PriceQ {
    pages: String,
    from: String,
    langs: String,
    model: String,
    overwrite: bool,
}

/// `POST /api/chapter/translate/stop?p=&ch=&run=`: Detener. The process is killed; the pages written stay, those not
/// done yet read `stopped`; each call that returned before was charged as it did, a call cut on its way costs nothing.
pub(crate) async fn app_stop(Query(q): Query<Q>, Query(w): Query<RunQ>) -> R {
    let id = w.run.ok_or_else(|| err(StatusCode::BAD_REQUEST, "run: the run to stop"))?;
    let known = with_run(id, |r| {
        if r.project != q.p || r.chapter != q.ch {
            return false;
        }
        r.stopped = true;
        r.stop.notify_one();
        true
    });
    if known != Some(true) {
        return Err(err(StatusCode::NOT_FOUND, format!("no translation {id} running here")));
    }
    Ok(Json(json!({"ok": true})))
}

fn rules_of(app: &App, p: &str) -> Result<(std::path::PathBuf, String, Value), ApiError> {
    library::project(&app.cfg, p)?;
    let path = app.cfg.root.join(p).join("rules.yaml");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let v = crate::rulesform::values(&text).unwrap_or(Value::Null);
    Ok((path, text, v))
}

/// `GET translate/suggestions?p=`: what the person's corrections of the translator suggest for the work's Reglas
/// (translator.rs `suggestions`), and how many corrections there are.
pub(crate) async fn suggestions_get(State(app): S, Query(q): Query<Q>) -> R {
    let (_, _, rules) = rules_of(&app, &q.p)?;
    let work = app.cfg.root.join(&q.p);
    Ok(Json(json!({"suggestions": translator::suggestions(&work, &rules), "corrections": translator::corrections(&work).len()})))
}

#[derive(Deserialize)]
pub(crate) struct SuggestionSaid {
    id: String,
    /// true: written into the rules by the rules form; false: not suggested again.
    accept: bool,
}

/// `POST /api/translate/suggestions?p=` `{id, accept}`: the owner's word. Accepted, the suggestion's change is saved
/// as the rules form saves it (`{ok: false, conflicts}` when the rules changed meanwhile: ask again).
pub(crate) async fn suggestions_post(State(app): S, who: crate::api::Who, Query(q): Query<Q>, Json(b): Json<SuggestionSaid>) -> R {
    let (path, _, rules) = rules_of(&app, &q.p)?;
    let work = app.cfg.root.join(&q.p);
    let Some(s) = translator::suggestions(&work, &rules).into_iter().find(|s| s["id"] == b.id.as_str()) else {
        return Err(err(StatusCode::NOT_FOUND, "no such suggestion (said already, or the rules have it now)"));
    };
    if b.accept {
        let change: crate::rulesform::Change = serde_json::from_value(s["change"].clone()).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let _one = crate::rulesform::WRITE.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::fs::read_to_string(&path).unwrap_or_default();
        match crate::rulesform::form_save(&now, &[change])? {
            Ok((text, _)) => crate::store::write_atomic(&path, text.as_bytes())?,
            Err(refused) => return Ok(Json(refused)),
        }
    }
    translator::say(&work, &b.id, if b.accept { "accepted" } else { "rejected" })?;
    tracing::info!("translator suggestion {} {} by {}", b.id, if b.accept { "accepted" } else { "rejected" }, who.0);
    Ok(Json(json!({"ok": true})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_efforts_and_ranges() {
        assert_eq!(translator_model("").as_deref(), Some(GEMINI), "Gemini by default: the best on the blind bench");
        assert_eq!(translator_model("gemini").as_deref(), Some(GEMINI));
        assert_eq!(translator_model("deepseek").as_deref(), Some("deepseek-flash"));
        assert_eq!(translator_model("opus").as_deref(), Some("claude-opus-5-5"));
        assert_eq!(translator_model("claude-haiku-5-5").as_deref(), Some("claude-haiku-5-5"));
        assert_eq!(translator_model("gpt-9"), None);
        assert_eq!(translator_model("claude-x; rm"), None);
        assert_eq!(effort_for("deepseek-flash"), "off");
        assert_eq!(effort_for("claude-sonnet-5-5"), "low");
        let all: Vec<String> = (1..=20).map(|i| format!("p{i:03}")).collect();
        let (got, unknown) = translate_range(&all, "", "p011");
        assert_eq!(got.first().map(String::as_str), Some("p011"));
        assert_eq!(got.len(), 10);
        assert!(unknown.is_empty());
        let (_, unknown) = translate_range(&all, "", "p099");
        assert_eq!(unknown, vec!["p099".to_string()]);
    }

    #[test]
    fn a_run_says_each_pages_state_at_once() {
        let id = 7_000_001;
        let rows: BTreeMap<String, Value> = ["p001", "p002", "p003"].iter().map(|p| (p.to_string(), json!({"page": p, "state": QUEUED}))).collect();
        runs().lock().unwrap().push(Run { id, owner: "t".into(), by: translator::by_of("deepseek-flash"), project: "w".into(), chapter: "c".into(), at: now_ms(), model: "deepseek-flash".into(), brief: None, corrections: 2, context_from: vec![], rows, coherence: None, end: None, stopped: false, stop: Default::default(), paid: Paid::default(), review: None, took: None });
        set_row(id, "p001", json!({"page": "p001", "state": WRITTEN}));
        set_row(id, "p002", json!({"page": "p002", "state": TRANSLATING}));
        let (v, ended) = said(id).unwrap();
        assert!(!ended);
        assert_eq!(v["states"], json!({"queued": 1, "reading": 0, "translating": 1, "written": 1, "adjusted": 0, "failed": 0, "kept": 0}));
        assert_eq!(v["done"], 1);
        assert_eq!(v["corrections_used"], 2);
        finish(id, json!({"secs": 1}));
        let (v, ended) = said(id).unwrap();
        assert!(ended);
        assert_eq!(v["end"]["secs"], 1);
    }

    #[test]
    fn stopped_pages_and_the_estimate() {
        let id = 7_000_002;
        let rows: BTreeMap<String, Value> = ["p001", "p002", "p003"].iter().map(|p| (p.to_string(), json!({"page": p, "state": QUEUED}))).collect();
        runs().lock().unwrap().push(Run { id, owner: "t".into(), by: translator::by_of("deepseek-flash"), project: "w".into(), chapter: "c".into(), at: now_ms(), model: "deepseek-flash".into(), brief: None, corrections: 0, context_from: vec![], rows, coherence: None, end: None, stopped: false, stop: Default::default(), paid: Paid::default(), review: None, took: None });
        set_row(id, "p001", json!({"page": "p001", "state": WRITTEN}));
        set_row(id, "p002", json!({"page": "p002", "state": TRANSLATING}));
        stopped_rows(id);
        let (v, _) = said(id).unwrap();
        let states: Vec<&str> = v["pages"].as_array().unwrap().iter().map(|r| r["state"].as_str().unwrap()).collect();
        assert_eq!(states, [WRITTEN, STOPPED, STOPPED], "what was written stays");
        // (20 pages: what was measured end to end, before the margin)
        assert!((estimate("claude-sonnet-5-5", 20) - 0.66).abs() < 1e-9);
        assert!((estimate("claude-sonnet-5-5", 2) - 0.12).abs() < 1e-9, "a short run pays its brief and its last look too");
        assert!((estimate("deepseek-flash", 20) - 0.051).abs() < 1e-9);
        assert_eq!(estimate("deepseek-flash", 0), 0.0);
        assert!((crate::credits::price(estimate("deepseek-flash", 20)) - 0.102).abs() < 1e-9, "the person pays twice");
    }

    // ---- the whole way: a stub translator (`/bin/sh`), people's Capibara state filled in (nothing is called)

    fn stub(tag: &str, translate: &str) -> (Arc<App>, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("capikoma-run-{tag}-{}-{}", std::process::id(), now_ms()));
        let work = root.join("w1");
        std::fs::create_dir_all(root.join(".capikoma")).unwrap();
        std::fs::create_dir_all(work.join("raw/c01")).unwrap();
        std::fs::create_dir_all(work.join(".capikoma/detect/c01")).unwrap();
        std::fs::write(work.join("rules.yaml"), "obra:\n  titulo: \"Obra Y\"\n  idiomas: [es]\n  idioma_base: es\n").unwrap();
        for p in ["p001", "p002"] {
            // (a 1x1 PNG, a raw only by its name here)
            std::fs::write(work.join(format!("raw/c01/{p}.png")), b"\x89PNG").unwrap();
            std::fs::write(work.join(format!(".capikoma/detect/c01/{p}.order.json")), "[]").unwrap();
        }
        let tools = root.join("tools");
        std::fs::create_dir_all(&tools).unwrap();
        std::fs::write(tools.join("page.py"), "cat >/dev/null\necho '{\"p001\":{\"items\":[{\"n\":1,\"text\":\"HI\"}]},\"p002\":{\"items\":[{\"n\":1,\"text\":\"HI\"}]}}'\n").unwrap();
        std::fs::write(
            tools.join("translate.py"),
            format!("req=$(cat)\nrun=$(printf '%s' \"$req\" | sed -n 's/.*\"run\":\"\\([0-9]*\\)\".*/\\1/p')\nhalt=$(printf '%s' \"$req\" | sed -n 's/.*\"halt\":\"\\([^\"]*\\)\".*/\\1/p')\ntouch \"$CAPIKOMA_ROOT/called\"\n{translate}\n"),
        )
        .unwrap();
        let t = crate::config::Tools { python: "/bin/sh".into(), cwd: tools.clone(), page: tools.join("page.py"), ..Default::default() };
        let app = crate::capibara::testing::app_in(&root, t);
        crate::capibara::testing::put_work_in(&app, "w1", 12);
        (app, root)
    }

    /// A call: its spend line written with the run's wallet and payer, then said (as translate.py does). `$1` its name.
    const CALL: &str = r#"call() { [ -e "$halt" ] && return; mkdir -p "$CAPIKOMA_ROOT/w1/.capikoma"; echo "{\"run\":\"$run\",\"call\":\"$1\",\"usd\":0.05,\"wallet\":\"$CAPIKOMA_WALLET\",\"by\":\"$CAPIKOMA_PAYER\",\"what\":\"chapter_translate\",\"day\":\"2026-11-10\"}" >> "$CAPIKOMA_ROOT/w1/.capikoma/ai-spend.jsonl"; echo "{\"spent\":{\"run\":\"$run\",\"call\":\"$1\",\"usd\":0.05}}"; sleep 0.3; }"#;
    const WRITES: &str = r#"echo '{"started":"p001"}'; echo '{"page":"p001","langs":{"es":{"text":"TEXTO: HOLA","entries":[{"n":1,"tag":"TEXTO","text":"HOLA"}]}}}'; echo '{"end":{"secs":1}}'"#;

    fn q() -> Q {
        serde_json::from_value(json!({"p": "w1", "ch": "c01"})).unwrap()
    }

    async fn wait_end(id: u64) -> Value {
        for _ in 0..200 {
            if let Some((v, true)) = said(id) {
                return v;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("the run didn't end: {:?}", said(id).map(|(v, _)| v));
    }

    /// Ana on scan 12 ("Mi Scan"), `puedeGastar` as given.
    fn ana(app: &App, gastar: bool) -> u64 {
        let s = crate::capibara::Scan { nombre: "Mi Scan".into(), puede_gastar: gastar, ..crate::capibara::testing::scan(12) };
        crate::capibara::testing::person(app, 5, "ana", vec![s]).user.id
    }

    fn spend_lines(root: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(root.join("w1/.capikoma/ai-spend.jsonl")).unwrap_or_default().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    #[tokio::test]
    async fn a_redraw_that_came_in_and_was_never_laid_in_is_laid_in() {
        // (SBR c5 p026: its red text's Manga LaMa result on the server for hours, the job laying it in lost to a restart)
        let (app, root) = stub("landing", "");
        let base = root.join("w1/.capikoma");
        std::fs::create_dir_all(base.join("pending/c01")).unwrap();
        std::fs::create_dir_all(base.join("work/redraw/c01/p001")).unwrap();
        std::fs::write(base.join("pending/c01/p001.json"), r#"[{"name":"fragment_2_1","n":2,"k":1}]"#).unwrap();
        assert_eq!(crate::api::land_forgotten(&app, 0), 0, "its picture hasn't come yet");
        std::fs::write(base.join("work/redraw/c01/p001/fragment_2_1.png"), b"png").unwrap();
        assert_eq!(crate::api::land_forgotten(&app, 0), 1);
        assert!(app.queue.list().iter().any(|j| j.page == "p001" && serde_json::to_string(&j.steps).unwrap().contains("fragment_2_1")));
        assert_eq!(crate::api::land_forgotten(&app, 0), 0, "a job on it already: not twice");
    }

    #[tokio::test]
    async fn a_language_lettered_already_is_not_lettered_again() {
        // (SBR p121: lettered again over an earlier run's texts, texts came out on top of texts)
        let (app, _root) = stub("lettered", "");
        let page = Page::new(&app.cfg, "w1", "c01", "p001").unwrap();
        assert!(!has_texts(&page, "es"));
        std::fs::create_dir_all(page.layers_cache().parent().unwrap()).unwrap();
        std::fs::write(page.layers_cache(), json!({"groups": {"lang_es": {"children": [{"name": "fragment_1_1"}]}, "lang_pt": {"children": []}}}).to_string()).unwrap();
        assert!(has_texts(&page, "es") && !has_texts(&page, "pt"));
    }

    #[tokio::test]
    async fn the_translators_write_never_takes_entries_it_didnt_write() {
        let (app, root) = stub("keep", "");
        let page = Page::new(&app.cfg, "w1", "c01", "p001").unwrap();
        let three = "TEXTO: UNO\n\nTEXTO: DOS\n\nGRITO: ¡TRES!";
        let person = crate::projectcfg::ScriptBody { text: Some(three.into()), pins: Some(vec![Some(1), Some(2), Some(3)]), ..Default::default() };
        assert!(crate::projectcfg::script_write(&app, &page, "es", person, "u:luis").is_ok());
        let by = translator::by_of("deepseek-flash");
        let answer = |text: &str, pins: Value| json!({"langs": {"es": {"text": text, "pins": pins, "entries": []}}});
        // (an overwrite of every entry, other words: written, each entry on its item)
        let row = write_translated(&app, "w1", "c01", "p001", &answer("TEXTO: ONE\n\nTEXTO: TWO\n\nGRITO: ¡THREE!", json!([1, 2, 3])), &by, true, false, None);
        assert_eq!(row["written"], json!(["es"]), "{row}");
        let s = crate::script::load(&page, "es");
        assert_eq!(s.entries.iter().map(|e| (e.text.as_str(), e.item)).collect::<Vec<_>>(), vec![("ONE", Some(1)), ("TWO", Some(2)), ("¡THREE!", Some(3))]);
        // (an answer that lost entries: refused, the guion as it was, the row says why)
        let row = write_translated(&app, "w1", "c01", "p001", &answer("TEXTO: UNO OTRA VEZ", json!([1])), &by, true, false, None);
        assert_eq!(row["written"], json!([]), "{row}");
        assert!(row["checks"]["es"]["error"].as_str().unwrap_or_default().contains("refused"), "{row}");
        assert_eq!(crate::script::load(&page, "es").entries.len(), 3, "nothing taken");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_start_rule_with_zero_negative_and_no_permission_and_no_model_call() {
        let (app, root) = stub("rule", &format!("{CALL}\ncall p.p001\n{WRITES}"));
        let user = ana(&app, true);
        // (nothing added: zero)
        let e = start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.err().unwrap();
        assert_eq!(e.0, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(e.1, "Mi Scan no tiene saldo de Capikoma. Recarga desde las ganancias del scan en Capibara Traductor.");
        // (below zero)
        app.credits.grant("scan:12", -0.42, "ajuste", "op").unwrap();
        assert_eq!(start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.err().unwrap().0, StatusCode::PAYMENT_REQUIRED);
        // (a balance, but no puedeGastar)
        app.credits.grant("scan:12", 1.0, "", "op").unwrap();
        let other = crate::capibara::testing::person(&app, 6, "beto", vec![crate::capibara::Scan { nombre: "Mi Scan".into(), puede_gastar: false, ..crate::capibara::testing::scan(12) }]).user.id;
        let e = start(&app, &q(), TranslateBody::default(), Some(other), "beto", "u:b".into()).await.err().unwrap();
        assert_eq!(e.0, StatusCode::FORBIDDEN);
        assert!(e.1.contains("No tienes permiso para gastar el saldo de Capikoma de Mi Scan"), "{}", e.1);
        // (another scan's balance doesn't count)
        app.credits.grant("scan:13", 50.0, "", "op").unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!root.join("called").exists(), "no model call for any of them");
        // (above zero, with the permission: it starts)
        assert!(start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.is_ok());
    }

    #[tokio::test]
    async fn each_call_is_charged_to_the_scans_balance_as_it_returns_and_the_end_says_it() {
        let (app, root) = stub("end", &format!("{CALL}\ncall p.p001\n{WRITES}"));
        let user = ana(&app, true);
        app.credits.grant("scan:12", 1.0, "", "op").unwrap();
        let id = start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.ok().unwrap();
        let v = wait_end(id).await;
        assert!((v["end"]["charge"].as_f64().unwrap() - 0.1).abs() < 1e-9, "twice 0.05: {v}");
        assert_eq!(v["end"]["usd"], 0.05);
        assert!((v["end"]["left"].as_f64().unwrap() - 0.9).abs() < 1e-9, "{v}");
        assert_eq!(v["end"]["scan"], "Mi Scan");
        let lines = spend_lines(&root);
        assert_eq!((lines[0]["wallet"].as_str(), lines[0]["by"].as_str()), (Some("scan:12"), Some("ana")), "the line is the charge, on the work's scan");
        assert!((crate::api::credits_left(&app, "scan:12") - 0.9).abs() < 1e-9);
        // (the mark on disk says it, for a server that restarts afterwards)
        let got = lost(&app, &q(), None).unwrap();
        assert!((got["end"]["charge"].as_f64().unwrap() - 0.1).abs() < 1e-9, "{got}");
        assert_eq!(got["end"]["said"], "it ended before the server restarted");
    }

    #[tokio::test]
    async fn a_run_that_wrote_no_page_still_pays_its_calls() {
        let fails = r#"echo '{"started":"p001"}'; echo '{"page":"p001","error":"boom"}'; echo '{"end":{"secs":1}}'"#;
        let (app, root) = stub("nopages", &format!("{CALL}\ncall p.p001\n{fails}"));
        let user = ana(&app, true);
        app.credits.grant("scan:12", 1.0, "", "op").unwrap();
        let id = start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.ok().unwrap();
        let v = wait_end(id).await;
        assert!((v["end"]["charge"].as_f64().unwrap() - 0.1).abs() < 1e-9, "the call answered badly, it cost: {v}");
        assert_eq!(spend_lines(&root).len(), 1);
    }

    #[tokio::test]
    async fn a_run_stops_new_calls_once_the_balance_is_at_zero_and_says_so() {
        let (app, root) = stub("halt", &format!("{CALL}\ncall brief\ncall p.p001\ncall p.p002\n{WRITES}"));
        let user = ana(&app, true);
        // (enough for one call and a bit: the first leaves it below zero, finished and charged in full)
        app.credits.grant("scan:12", 0.06, "", "op").unwrap();
        let id = start(&app, &q(), TranslateBody::default(), Some(user), "ana", "u:a".into()).await.ok().unwrap();
        let v = wait_end(id).await;
        assert_eq!(spend_lines(&root).len(), 1, "no new call once the balance is at zero: {v}");
        assert_eq!(v["end"]["out_of_balance"], true);
        assert_eq!(v["end"]["halted"], true);
        assert!((v["end"]["left"].as_f64().unwrap() + 0.04).abs() < 1e-9, "a little below zero: {v}");
        // (and nothing new starts until a top-up)
        assert_eq!(start(&app, &q(), TranslateBody { overwrite: true, ..Default::default() }, Some(user), "ana", "u:a".into()).await.err().unwrap().0, StatusCode::PAYMENT_REQUIRED);
    }

    #[tokio::test]
    async fn a_run_cut_by_a_restart_says_what_its_calls_charged() {
        let (app, root) = stub("cut", "exit 0");
        let id = 1_700_000_000_000u64;
        std::fs::write(root.join("w1/.capikoma/ai-spend.jsonl"), format!("{{\"run\":\"{id}\",\"call\":\"brief\",\"usd\":0.05,\"wallet\":\"scan:12\"}}\n")).unwrap();
        mark(&app, "w1", "c01", id, false, None);
        let end = lost(&app, &q(), Some(id)).unwrap();
        assert_eq!(end["end"]["restarted"], true, "{end}");
        assert!((end["end"]["charge"].as_f64().unwrap() - 0.1).abs() < 1e-9, "charged when it returned, once: {end}");
    }

    #[tokio::test]
    async fn an_agent_pays_from_the_works_scan_as_its_person_may() {
        let (app, root) = stub("agent", &format!("{CALL}\ncall p.p001\n{WRITES}"));
        let user = ana(&app, true);
        let t = Token { id: "t1".into(), name: "a".into(), hash: "h".into(), projects: vec!["w1".into()], new_works: false, perms: [perms::LETRISTA.to_vec(), vec![perms::Perm::Spend]].concat(), wallet: String::new(), by: "ana".into(), user: Some(user), created: 0, used: 0, calls: 0, expires: 0, revoked: 0, capibot: 0, chapter: String::new() };
        // (a token that can't spend never starts it, whatever the balance)
        let no = Token { perms: perms::LETRISTA.to_vec(), ..t.clone() };
        let e = post(State(app.clone()), Agent(no.clone()), Query(q()), Json(TranslateBody::default())).await.err().unwrap();
        assert_eq!(e.0, StatusCode::FORBIDDEN, "no «Gastar créditos»: {}", e.1);
        let e = post(State(app.clone()), Agent(t.clone()), Query(q()), Json(TranslateBody::default())).await.err().unwrap();
        assert_eq!(e.0, StatusCode::PAYMENT_REQUIRED, "the same rule: no balance");
        app.credits.grant("scan:12", 1.0, "", "op").unwrap();
        let e = post(State(app.clone()), Agent(no), Query(q()), Json(TranslateBody::default())).await.err().unwrap();
        assert_eq!(e.0, StatusCode::FORBIDDEN, "nor with a balance");
        assert!(spend_lines(&root).is_empty(), "nothing was spent");
        let _ = post(State(app.clone()), Agent(t), Query(q()), Json(TranslateBody::default())).await.ok().unwrap();
        for _ in 0..200 {
            if !spend_lines(&root).is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert_eq!(spend_lines(&root)[0]["wallet"], "scan:12");
    }
}
