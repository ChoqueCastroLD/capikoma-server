//! Chapter mode: one agent does a whole chapter in a handful of calls, the server doing the pages side by side. The
//! guide once with each page's own items (`GET /?chapter=1`), the whole guion in one call (`PUT chapter/script`), a tool on
//! every page in one call (`POST chapter/tools`: a job per page on the queue, answered at once), one wait for them
//! (`GET chapter/wait`) and one for Manga LaMa, with the review of the pages that had masks (`GET chapter/lama`). A fix on
//! one page stays the page's call; a run is kept in the state folder (`chapter-runs.json`): after a restart its pages
//! still queued go on, the ones the restart cut are queued again, and `wait` answers as before.

use super::*;
use crate::agentperms::CHAPTER_TOOLS;
use crate::jobs::{Job, State as JobState};
use std::collections::BTreeMap;

/// Pages nobody has read yet, read at once (OCR and the layout model at 2 threads each; the mask model takes its own slot).
const READ_AT_ONCE: usize = 3;
/// How long a guide or a guion's write waits for pages nobody read: what's left goes on, and is said so.
const READ_WAIT: u64 = 40;
/// The longest the items already read may take: a slow machine's guide answers what it has, within the proxy's limit.
const ITEMS_WAIT: u64 = 20;
/// How long a guion's write waits for its fit, in seconds.
const FIT_WAIT: u64 = 30;
/// A finished run is forgotten after this long.
pub(super) const RUN_KEPT_MS: u64 = 6 * 3_600_000;

/// A page of a run: its job, and what it came to once the job ended and its results were read (`row_of`).
#[derive(Serialize, Deserialize, Clone)]
struct PageRun {
    page: String,
    job: u64,
    started: u64,
    row: Option<Value>,
    /// Where its job writes the tools' results (`results_path`).
    #[serde(default)]
    out: String,
}

#[derive(Serialize, Deserialize, Clone)]
struct Run {
    id: u64,
    token: String,
    project: String,
    chapter: String,
    tool: String,
    at: u64,
    pages: Vec<PageRun>,
    /// The call's headers that make its answers' links (host, forwarded host and proto): a run resumed after a
    /// restart answers the same links.
    #[serde(default)]
    headers: Vec<(String, String)>,
}

fn runs_path(app: &App) -> std::path::PathBuf {
    app.cfg.state_dir().join("chapter-runs.json")
}

/// The runs written down, as they are now (each change of a run's pages).
fn save_runs(app: &App) {
    let body = serde_json::to_vec(&*runs().lock().unwrap()).unwrap_or_default();
    if let Err(e) = write_atomic(&runs_path(app), &body) {
        eprintln!("chapter runs: not saved: {e}");
    }
}

/// What the server's restart cut on a job (jobs.rs, `Queue::new`).
fn cut_by_restart(j: &Job) -> bool {
    j.state == JobState::Failed && j.error.as_deref().is_some_and(|e| e.starts_with("Se reinició el servidor"))
}

/// At the server's start: the runs from before, and their pages not ended going on (a job still queued, waited for;
/// one the restart cut, queued again with the same steps). A page whose token is gone stays as it is, said by `wait`.
pub(super) fn resume_runs(app: &Arc<App>) {
    let Some(mut list) = std::fs::read(runs_path(app)).ok().and_then(|b| serde_json::from_slice::<Vec<Run>>(&b).ok()) else { return };
    let now = now_ms();
    list.retain(|r| now.saturating_sub(r.at) < RUN_KEPT_MS);
    let tokens = app.agent_tokens.list(None);
    let mut go = vec![];
    for r in list.iter_mut() {
        let Some(t) = tokens.iter().find(|t| t.id == r.token) else { continue };
        let mut h = HeaderMap::new();
        for (k, v) in &r.headers {
            if let (Ok(k), Ok(v)) = (header::HeaderName::from_bytes(k.as_bytes()), header::HeaderValue::from_str(v)) {
                h.insert(k, v);
            }
        }
        for p in r.pages.iter_mut().filter(|p| p.row.is_none() && !p.out.is_empty()) {
            let Some(j) = app.queue.get(p.job) else { continue };
            let Ok(page) = Page::new(&app.cfg, &r.project, &r.chapter, &p.page) else { continue };
            if cut_by_restart(&j) {
                p.job = app.queue.push_for(&page, j.steps.clone(), &format!("agente:{}", t.name), None).id;
            } else if j.finished() {
                continue;
            }
            go.push((t.clone(), h.clone(), page, r.id, p.job, std::path::PathBuf::from(&p.out)));
        }
    }
    let n = go.len();
    runs().lock().unwrap().extend(list);
    save_runs(app);
    for (t, h, page, run, job, out) in go {
        let before = lama_waiting(app, &page);
        tokio::spawn(finish(app.clone(), t, h, page, run, job, out, before));
    }
    if n > 0 {
        eprintln!("chapter runs: {n} page(s) of the runs from before the restart go on");
    }
}

/// The headers a run keeps (`Run::headers`).
fn kept_headers(h: &HeaderMap) -> Vec<(String, String)> {
    ["host", "x-forwarded-host", "x-forwarded-proto"].iter().filter_map(|k| Some((k.to_string(), h.get(*k)?.to_str().ok()?.to_string()))).collect()
}

fn runs() -> &'static Mutex<Vec<Run>> {
    static R: OnceLock<Mutex<Vec<Run>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

// ---- which pages

/// A chapter's pages, in their order, or why not.
pub(super) fn chapter_pages(app: &App, q: &Q) -> Result<Vec<String>, ApiError> {
    if q.p.is_empty() || q.ch.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p (the work) and ch (the chapter) are needed"));
    }
    library::safe_rel(&q.ch)?;
    library::project(&app.cfg, &q.p)?;
    // (less the pages marked as not translated: a cover, an index)
    let dir = app.cfg.root.join(&q.p);
    let skip = library::skipped_pages(&dir, &q.ch);
    Ok(library::list_pages(&dir, &q.ch).into_iter().filter(|p| !skip.contains(p)).collect())
}

/// A page said by its name, by `#n` (the n-th of the chapter, from 1), or by the end of its name when only one ends so
/// (`images-3` for `pdfcoffee.com_…-images-3`; a number not cut from a longer one: `3` isn't `…-13`'s end).
fn page_at(all: &[String], said: &str) -> Option<usize> {
    if let Some(i) = all.iter().position(|p| p == said) {
        return Some(i);
    }
    if let Some(n) = said.strip_prefix('#').and_then(|n| n.trim().parse::<usize>().ok()) {
        return (1..=all.len()).contains(&n).then(|| n - 1);
    }
    let digit_led = said.starts_with(|c: char| c.is_ascii_digit());
    let ends: Vec<usize> = all
        .iter()
        .enumerate()
        .filter(|(_, p)| p.len() > said.len() && p.ends_with(said) && !(digit_led && p[..p.len() - said.len()].ends_with(|c: char| c.is_ascii_digit())))
        .map(|(i, _)| i)
        .collect();
    (ends.len() == 1).then(|| ends[0])
}

/// `all`, or pages apart by commas (a name, `#n`, or the end of a name: `page_at`), `a..b` for those from a to b in the chapter's order (`#3..#38`). -> (the pages asked for, in the chapter's order; what the chapter doesn't have).
pub(crate) fn chosen(all: &[String], said: &str) -> (Vec<String>, Vec<String>) {
    let said = said.trim();
    if said.is_empty() || said == "all" {
        return (all.to_vec(), vec![]);
    }
    let (mut want, mut unknown) = (std::collections::HashSet::new(), vec![]);
    for part in said.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(i) = page_at(all, part) {
            want.insert(all[i].clone());
            continue;
        }
        let at = |name: &str| page_at(all, name.trim());
        match part.split_once("..").and_then(|(a, b)| Some((at(a)?, at(b)?))) {
            Some((a, b)) => want.extend(all[a.min(b)..=a.max(b)].iter().cloned()),
            None => unknown.push(part.to_string()),
        }
    }
    (all.iter().filter(|p| want.contains(*p)).cloned().collect(), unknown)
}

pub(super) fn page_in(app: &App, q: &Q, pg: &str) -> Result<Page, ApiError> {
    Ok(Page::new(&app.cfg, &q.p, &q.ch, pg)?)
}

// ---- reading

/// The items of these pages as far as they were read, a few processes side by side (no model runs; a raw's measures are made anew once per deploy, 3 s of a page). -> {page: detect's answer, null when nobody read it yet}; a page that took past `ITEMS_WAIT` isn't there, and goes on.
pub(super) async fn items_read(app: &Arc<App>, project: &str, chapter: &str, pages: &[String]) -> BTreeMap<String, Value> {
    let size = pages.len().div_ceil(READ_AT_ONCE).max(1);
    let mut ends = vec![];
    for part in pages.chunks(size) {
        let (app, p, c, part) = (app.clone(), project.to_string(), chapter.to_string(), part.to_vec());
        ends.push(tokio::spawn(async move {
            let got = tokio::time::timeout(std::time::Duration::from_secs(ITEMS_WAIT), python(&app, &["agent-items", &p, &c, "-"], Some(json!(part)))).await;
            got.ok().and_then(Result::ok).and_then(|b| serde_json::from_slice::<BTreeMap<String, Value>>(&b).ok()).unwrap_or_default()
        }));
    }
    let mut out = BTreeMap::new();
    for e in ends {
        out.extend(e.await.unwrap_or_default());
    }
    out
}

/// The pages nobody read, read side by side, waited for `READ_WAIT`: what isn't done by then goes on.
pub(super) async fn read_them(app: &Arc<App>, project: &str, chapter: &str, pages: Vec<String>) {
    static ROOM: OnceLock<Arc<tokio::sync::Semaphore>> = OnceLock::new();
    static READING: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let room = ROOM.get_or_init(|| Arc::new(tokio::sync::Semaphore::new(READ_AT_ONCE))).clone();
    let reading = READING.get_or_init(Default::default);
    let mut ends = vec![];
    for pg in &pages {
        let key = format!("{project}/{chapter}/{pg}");
        if !reading.lock().unwrap().insert(key.clone()) {
            continue;
        }
        let (app, room, p, c, g) = (app.clone(), room.clone(), project.to_string(), chapter.to_string(), pg.clone());
        ends.push(tokio::spawn(async move {
            if let Ok(_place) = room.acquire().await {
                if let Err(e) = python(&app, &["agent-tool", &p, &c, &g], Some(json!({"name": "detect", "args": {"scale": 1, "raw": true}}))).await {
                    tracing::warn!("chapter: items of {key}: {}", e.1);
                }
            }
            reading.lock().unwrap().remove(&key);
        }));
    }
    let _ = tokio::time::timeout(std::time::Duration::from_secs(READ_WAIT), futures_all(ends)).await;
}

/// Whether detect has written the page's items (none is an answer: a page with no lettering).
pub(super) fn order_written(page: &Page) -> bool {
    page.dir.join(".capikoma").join("detect").join(&page.chapter).join(format!("{}.order.json", page.page)).exists()
}

async fn futures_all(ends: Vec<tokio::task::JoinHandle<()>>) {
    for e in ends {
        let _ = e.await;
    }
}

// ---- the guide

/// An item in a line: its number, its tag, the OCR's words, its room; what else it is only when it is. `words` false: only what a clean needs.
fn item_line(it: &Value, tags: &[crate::script::Tag], raw: Option<(u32, u32)>, words: bool) -> String {
    let mut l = it["n"].to_string();
    if words {
        if let Some(r) = it["font_hint"]["role"].as_str() {
            let name = tags.iter().find(|t| t.role == r).map_or(r, |t| t.name.as_str());
            l.push(' ');
            l.push_str(name);
        } else if let Some(t) = tags.iter().find(|t| t.role == "sound").filter(|_| it["sfx"] == true) {
            // (a sound the reading gave no role takes the work's sound tag: untagged it went in TEXTO's face and size)
            l.push(' ');
            l.push_str(&t.name);
        }
        l.push(' ');
        l.push_str(&it["text"].to_string());
        if let Ok(r) = serde_json::from_value::<crate::script::Room>(it["room"].clone()) {
            l.push_str(&format!(" {}{}x{}", if r.doubtful(it["text"].as_str()) { "~" } else { "" }, r.lines, r.chars));
        }
    }
    for k in ["sign", "sfx", "lettering", "partial", "column"] {
        if it[k] == true {
            l.push(' ');
            l.push_str(k);
        }
    }
    if it["sure"] == false && it["sign"] != true {
        l.push_str(" unsure");
    }
    if let Some(w) = it["in_art"].as_str() {
        l.push_str(&format!(" in_art:{w}"));
    }
    if let Some(w) = it["translate"].as_str() {
        l.push_str(&format!(" translate:{w}"));
    }
    if words {
        // (where to read it up close, only when it's needed: small at raw.jpg's size, or the OCR couldn't read it)
        let k = raw.map_or(1.0, |(w, h)| 1400.0 / f64::from(w.max(h).max(1)));
        let small = it["in_art"].is_null() && it["hint"]["letter_height"].as_f64().is_some_and(|lh| lh * k < SMALL_PX);
        if small || it["text"].as_str().is_none_or(|t| t.contains("[?]")) {
            if let Some(b) = it["text_box"].as_array() {
                l.push_str(&format!(" zoom:{}", b.iter().map(|x| x.as_f64().unwrap_or(0.0).round().to_string()).collect::<Vec<_>>().join(",")));
            }
        }
    }
    l
}

/// A page where it stands, in words kept short: what isn't there isn't said.
fn state_said(s: &Value) -> String {
    let mut l = vec![];
    for (k, w) in [("guion", "guion"), ("typed", "typed"), ("cleaned", "cleaned"), ("waiting_lama", "waiting LaMa"), ("open_notes", "open notes")] {
        if s[k].as_u64().unwrap_or(0) > 0 {
            l.push(format!("{w} {}", s[k]));
        }
    }
    if s["guion_written"] == true && s["guion"].as_u64().unwrap_or(0) == 0 {
        l.push("nothing to letter".into());
    }
    if let Some(v) = s["reviewed"].as_str() {
        l.push(format!("review {v}"));
    }
    if l.is_empty() { "nothing yet".into() } else { l.join(", ") }
}

/// The part of the guide that's a page's own.
/// The page's sounds the OCR read nothing of, drawn a letter apiece in one row (their boxes share their height): their numbers left to
/// right, a row each. The guide listed them by number, the other way round, and three agents of four wrote FP p017's B L A M as B A A M.
fn letter_rows(items: &[Value]) -> Vec<Vec<u64>> {
    let b = |it: &Value| -> Option<[f64; 4]> {
        let v: Vec<f64> = it["text_box"].as_array()?.iter().filter_map(Value::as_f64).collect();
        (v.len() == 4).then(|| [v[0], v[1], v[2], v[3]])
    };
    let mut lone: Vec<(u64, [f64; 4])> = items.iter().filter(|it| it["sfx"] == true && it["text"].as_str().is_none_or(|t| t.contains("[?]"))).filter_map(|it| Some((it["n"].as_u64()?, b(it)?))).collect();
    lone.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]));
    let mut rows: Vec<Vec<(u64, [f64; 4])>> = vec![];
    for (n, bx) in lone {
        let same = |o: &[f64; 4]| (bx[3].min(o[3]) - bx[1].max(o[1])) >= 0.3 * (bx[3] - bx[1]).min(o[3] - o[1]);
        match rows.iter_mut().find(|r| r.iter().any(|(_, o)| same(o))) {
            Some(r) => r.push((n, bx)),
            None => rows.push(vec![(n, bx)]),
        }
    }
    rows.into_iter().filter(|r| r.len() > 1).map(|r| r.into_iter().map(|(n, _)| n).collect()).collect()
}

fn page_said(pg: &str, state: &Value, det: &Value, tags: &[crate::script::Tag], words: bool) -> String {
    let raw: Option<(u32, u32)> = serde_json::from_value(state["raw_size"].clone()).ok();
    let size = raw.map_or(String::new(), |(w, h)| format!(" {w}x{h}"));
    let mut out = format!("### {pg}{size}: {}\n", state_said(state));
    for it in det["items"].as_array().into_iter().flatten() {
        out.push_str(&item_line(it, tags, raw, words));
        out.push('\n');
    }
    if words {
        for row in letter_rows(det["items"].as_array().map_or(&[][..], Vec::as_slice)) {
            out.push_str(&format!("items {}: one word drawn letter by letter, in reading order (left to right): each is the one letter at its zoom\n", row.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")));
        }
    }
    let rej: Vec<String> = det["rejected"].as_array().into_iter().flatten().filter_map(|r| r["n"].as_u64()).map(|n| n.to_string()).collect();
    if !rej.is_empty() {
        out.push_str(&format!("rejected: {}\n", rej.join(", ")));
    }
    out
}

/// What the recipe of a part says. `{CQ}`: the chapter's query.
const CHAPTER_START: &str = "`mkdir -p ~/.config/capikoma; curl -sS '{BASE}/v.sh?{CQ}' -o ~/.config/capikoma/v.sh; . ~/.config/capikoma/v.sh && vchraws`: every raw of the chapter, side by side, at a width that reads, in one folder. It prints their absolute paths: open them all together, in one turn";

const CHAPTER_HEAD: &str = "# Capikoma · chapter {CH} of {P}: {COUNT} pages ({LIST})\n\nBase language: {LANG}. Only this HTTP API, free; whoever has a page open sees each change land. **Your person asked for the whole chapter at once: the server does the pages side by side.** (Asked for one page, or nothing said: one page at a time, by each page's link, is their rule.) Several agents can share a chapter: nobody's call holds another's for long, a page's jobs keep their order. Every command starts with `. ~/.config/capikoma/v.sh && `, from any folder; a helper says how it's used with no arguments, each prints a short summary. Some pages only: `&pages=p003,p007` or `&pages=p003..p007` here (by their place in the chapter: `#3..#38`; or by the end of their names: `images-3..images-38`), and the same after `vchrun`. Your token: `$CAPIKOMA_AUTH` if set (a file with the header), else `~/.config/capikoma/auth`; none: ask your person for an API token (Capikoma, Configuración, API para agentes, Nuevo token), never in an address. A 403 names what it lacks: ask for that in those words.\n\n";

const RECIPE_TODO: &str = "**Your calls, in this order**:\n\n1. {START}.\n2. {GUION_STEP}\n3. `vchrun page_auto`: every page with a guion cleaned, lettered, reviewed and fixed, a job per page. It answers at once.\n4. `vchwait` (85 s at most each): a line per page; again until it says `all done`: then only the pages with problems, each with its exact `fix`, and each of their sheets saved. The pages that came out `bueno` say nothing more. {LOOK}{MASKS}\n5. Fixes of every page in one call: `vchfix fix.json`, with `{\"p005\":[{\"name\":\"edit_text\",\"input\":{\"n\":7,\"size\":24}}],\"p010\":[…]}` (## Fixes; a review ends each by itself), then `vchwait`. At most 5 rounds a page.\n6. `vchlama`: one wait for all of Manga LaMa, said at once if no PC is connected, how many fragments are left; again until nothing waits. Then it reviews the pages that had masks side by side and answers like `vchwait`. The page isn't finished until then.\n7. `vchdone \"what you did, one sentence in Spanish\"`, once; then your reply.\n\n";
const RECIPE_TIPEO: &str = "**Only the type, the whole chapter: your calls, in this order**:\n\n1. {START}.\n2. {GUION_STEP} If someone else translates, skip this: `vget pages` says which are written (`guion_written`; with no entries, that page has nothing to letter).\n3. `vchrun type_auto`: every page with a guion lettered over its base, reviewed and fixed, a job per page. It answers at once. **The raw's letters stay under your text and that is the result**: do not clean, ask for Manga LaMa or upscale.\n4. `vchwait` (85 s at most each): a line per page; again until it says `all done`: then only the pages with problems, each with its exact `fix`, and each of their sheets saved. The pages that came out `bueno` say nothing more. {LOOK}\n5. Fixes of every page in one call: `vchfix fix.json`, with `{\"p005\":[{\"name\":\"edit_text\",\"input\":{\"n\":7,\"size\":24}}],\"p010\":[…]}` (## Fixes; a review ends each by itself), then `vchwait`.\n6. `vchdone \"what you did, one sentence in Spanish\"`, once; then your reply: that the pages have no clean yet.\n\n";
const RECIPE_LIMPIEZA: &str = "**Only the clean, the whole chapter: your calls, in this order**:\n\n1. `mkdir -p ~/.config/capikoma; curl -sS '{BASE}/v.sh?{CQ}' -o ~/.config/capikoma/v.sh; . ~/.config/capikoma/v.sh && vchrun clean_items`: every page's items cleaned, every sure mask queued for Manga LaMa, a job per page. It answers at once.\n2. `vchwait` (85 s at most each): a line per page; again until it says `all done`: the pages with something left, and what.{MASKS}\n3. `vchlama`: one wait for all of Manga LaMa, said at once if no PC is connected, how many fragments are left; again until nothing waits. Then it reviews the pages that had masks side by side and answers like `vchwait`.\n4. Fixes of every page in one call: `vchfix fix.json`, with `{\"p005\":[{\"name\":\"clean_items\",\"input\":{\"items\":[3],\"redo\":true}}],\"p010\":[…]}` (## Fixes; a review ends each by itself), then `vchwait`. No guion, no texts: a text someone typed stays where it is, with its words, while its letters go.\n5. `vchdone \"what you did, one sentence in Spanish\"`, once; then your reply.\n\n";
const RECIPE_GUION: &str = "**Only the translation, the whole chapter: your calls, in this order**:\n\n1. {START}.\n2. {GUION_STEP} A page with nothing to letter goes too, empty (`\"p001\":\"\"`): whoever letters then knows not to wait for it. That's your whole part: others letter from it (`vch` shows them which pages have a guion, `vchrun type_auto` letters those) and clean. No lettering tools.\n3. `vchdone \"what you did, one sentence in Spanish\"`, once; then your reply.\n\n";

/// The guion's step: the chapter translator first where the server has paid AI, then the agent's own look; by hand where not.
const GUION_BY_TRANSLATOR: &str = "`vchtranslate sonnet`: the chapter's translator writes every page's guion from the raws (a model call per page, all at once, a minute or so; the pages before carry on; `vchtranslate wait` until it says `ended`; no glossary review unless you ask it: `review: true` in the body ends after the brief with `review.rows`, then the same POST with `reviewed: <its run>` and `glossary` writes your approved terms and translates with that brief). Then read it against the raws you opened and fix what you see, one `vchput guion.json` with only the pages you change (below), and what it prints.";
const GUION_BY_HAND: &str = "`vchput guion.json`, your translation of every page at once (below). Fix what it prints and put again.";

const LOOK_RAPIDO: &str = "**Fast**: look at those sheets only, and fix only what they or `left` show; `vchlook` saves the whole chapter small in one picture, one cheap look for an empty balloon or a page gone wrong that no review saw.";
const LOOK_CALIDAD: &str = "**Maximum quality**: `vchlook all` saves every page beside its raw, side by side: open them all, and fix what your eye sees too.";
const MASKS_CALIDAD: &str = " **Then the masks, before any fix**: `vchmasks`, look at each, decide them all in one `vchmasks decide.json` (## Masks before Manga LaMa).";
const MASKS_BOTH: &str = " In Maximum quality, **then the masks, before any fix**: `vchmasks`, look at each, decide them all in one `vchmasks decide.json` (## Masks before Manga LaMa).";
const MASKS_SECTION: &str = r##"## Masks before Manga LaMa (Maximum quality)

In Maximum quality page_auto makes each Manga LaMa mask and **holds** it: nothing is redrawn until you decide it; the raw shows there meanwhile (review: `m3 (held)`).
1. **Look**: `vchmasks` (a chapter: a picture per page in masks/, open them all in one turn) or `vmasks` (a page: masks.jpg). Each mask: red over the raw | the raw | the mask model's pieces numbered (green: in it, orange: left out), and a line: its item and words, px, pieces in and out, measured doubts, and `Without looking:`.
2. **A right mask**: red on every letter of its item, their outline and halo, and on nothing else: no face, hand, hair, balloon line or panel border. A border or line the letters cut is in it, so it is redrawn whole. On a busy drawing, one word or line per mask.
3. **Decide all in one call**: `vchmasks decide.json` with `{"p005":{"m3":"ok","m4":{"out":[12]},"m6":"no"},"p010":{"rest":"ok"}}` (a page: `vmasks decide.json`, `{"m3":"ok",…}`):
   - right: `"ok"`, queued for Manga LaMa; `"rest":"ok"`: the page's others.
   - a letter or its outline left out (orange on a letter; "letters of the item outside"): `{"add":[ids]}`; what no piece covers: `{"from":"letters"}` or `{"strokes":[{"points":[[x,y],…],"size":10}]}` (raw px).
   - a face, hand, hair or line taken ("doubted pieces in it", red on the drawing): `{"out":[ids]}` or `{"erase":[strokes]}`.
   - a grey edge left round the letters: `{"grow":6}` (raw px of halo, made again from its item's pieces).
   - no text at all: `"no"`: the art stays.
   A change answers its new picture: look, then `ok` or change it again in the next call.
4. **No eyes** (a model that can't see pictures): send what each line's `Without looking:` says, the rule from the measures alone: its item's letters out, add them; doubted pieces past its letters, out; on no item and no text piece, no; else ok.
What nobody decided is queued as it is at `done`/`vchdone`, or by the server 15 min after it was made or last changed: a person's page is not held up by a look that doesn't come. Say in your reply what you changed.

"##;
const LOOK_BOTH: &str = "Your person chooses: **Fast** (`&modo=rapido`): look at those sheets only, and fix only what they or `left` show; `vchlook` saves the whole chapter small in one picture, one cheap look for an empty balloon or a page gone wrong that no review saw. **Maximum quality** (`&modo=calidad`): `vchlook all` saves every page beside its raw, side by side: open them all, and fix what your eye sees too.";

const GUION_SECTION: &str = "## The guion\n\n`vchput guion.json` with `{\"pages\":{\"p001\":{\"text\":\"TEXTO: …\\n\\nGRITO: ¡Oye!\",\"pins\":[1,2]},\"p002\":{…}}}`: each page's text, an entry per item that takes one, split by a blank line, each `TAG: words` (no tag: TEXTO; a line starting `#` or `//` is a comment, never lettered), and `pins`, the item each entry is for in the same order (`null`: the next free item), so it never lands on another. The text never says the items. `\"dry\":true` answers the same and writes nothing. It prints only what needs a change, per page: `too_long`, `checks` (`english`, `marks`, `name`, `tag`), `accents`, entries that went nowhere, items left with none. Letters are never rejected: every word on the raw (a sound, a sign, a shout drawn on the art, an `unsure` item with letters) takes an entry, goes from the clean and is lettered again like the raw. Marks alone are text too: a balloon with only `...`, `!` or `?` takes its entry the Spanish way (`. . .` or `...`, `¡!`, `¿?`, `¡¿?!`). Only an item with neither letters nor marks (an empty balloon, a tail, a drawing): `{\"name\":\"detect\",\"args\":{\"reject\":[7]}}` by `. ~/.config/capikoma/v.sh p003 && vpost measure r.json`, never an empty `TEXTO:`. Writing a page again keeps what is placed; only a guion a person wrote keeps its words, and the answer says so. A page's items are below: `room` is a guess at what fits. `too_long` (`p015 10: about 9 of 14 letters fit at the raw's size`) is measured, in its font and room, where no layout holds your words near the raw's size: write within it the first time, a text set smaller costs a round after lettering.\n\n";

/// `## heading` to the next `## `, of a text.
fn section<'a>(text: &'a str, heading: &str) -> &'a str {
    let Some(i) = text.find(heading) else { return "" };
    let after = i + heading.len();
    let end = text[after..].find("\n## ").map_or(text.len(), |j| after + j + 1);
    &text[i..end]
}

/// A paragraph of a text, by its first words.
fn paragraph<'a>(text: &'a str, start: &str) -> &'a str {
    let Some(i) = text.find(start) else { return "" };
    let end = text[i..].find("\n\n").map_or(text.len(), |j| i + j + 2);
    &text[i..end]
}

/// The guide's text that's said once for a chapter: the recipe of its part, how to write the guion, how to fix, how to translate.
pub(super) fn recipe(base: &str, q: &Q, base_lang: &str, paid: bool, modo: &str, parte: &str, pages: &[String]) -> String {
    let list = match pages {
        [] => String::new(),
        [one] => one.clone(),
        [a, .., b] => format!("{a} to {b}"),
    };
    let cq = format!("p={}&ch={}", enc(&q.p), enc(&q.ch));
    let (recipe, typing, guion_only, cleaning) = match parte {
        "tipeo" | "type" => (RECIPE_TIPEO, true, false, false),
        "limpieza" | "clean" => (RECIPE_LIMPIEZA, false, false, true),
        "guion" => (RECIPE_GUION, false, true, false),
        _ => (RECIPE_TODO, false, false, false),
    };
    let look = match modo {
        "rapido" | "rápido" | "fast" => LOOK_RAPIDO,
        "calidad" | "quality" => LOOK_CALIDAD,
        _ => LOOK_BOTH,
    };
    let (masks, masks_on) = match modo {
        "rapido" | "rápido" | "fast" => ("", false),
        "calidad" | "quality" => (MASKS_CALIDAD, true),
        _ => (MASKS_BOTH, true),
    };
    let masks_on = masks_on && !typing && !guion_only;
    let page_q = Q { p: q.p.clone(), ch: q.ch.clone(), pg: pages.first().cloned().unwrap_or_default(), ..Default::default() };
    // (the page's guide is the one source of what's said of fixes and translation)
    let of_page = page_guide(base, &page_q, base_lang, paid, modo, if guion_only { "guion" } else if typing { "tipeo" } else if cleaning { "limpieza" } else { "" }, None);
    let mut out = CHAPTER_HEAD.to_string();
    out.push_str(&recipe.replace("{GUION_STEP}", if paid { GUION_BY_TRANSLATOR } else { GUION_BY_HAND }).replace("{START}", CHAPTER_START).replace("{LOOK}", look).replace("{MASKS}", if masks_on { masks } else { "" }));
    if guion_only {
        out.push_str("**Tags carry a look through the work**: an entry says its tag, by its look, the work's are listed below. No look of your own: that's the letterer's.\n\n");
    } else if !cleaning {
        out.push_str(paragraph(&of_page, "**Tags carry a look"));
    }
    out.push_str(&format!("**The task**: {}\n\n", if guion_only { format!("translate the chapter's raws into {base_lang}: the guion only.") } else if typing { format!("letter the pages translated from the raw into {base_lang}, over the base as it is.") } else if cleaning { "take the raw's letters off the pages. Nothing else.".to_string() } else { format!("clean the pages and letter them translated from the raw into {base_lang}; each stays at the raw's size; other languages only when asked.") }));
    if !guion_only {
        out.push_str(paragraph(&of_page, "**Coordinates: raw px everywhere.**").replace("The raw is `raw_size` (in `GET page`) px; ", "Each page says its raw's size; ").as_str());
    }
    if !cleaning {
        out.push_str(GUION_SECTION);
    }
    if masks_on {
        out.push_str(MASKS_SECTION);
    }
    if !guion_only {
        out.push_str(section(&of_page, "## Fixes"));
    }
    if !cleaning {
        out.push_str(section(&of_page, "## Translating"));
        out.push('\n');
    }
    // (the whole work: when to ask the person and which tool when, the guide's and the skills' own section, read here too;
    // a part alone says only its own)
    if !(guion_only || typing || cleaning) {
        out.push_str(&super::paid_parts("{ASKING}", paid));
        out.push('\n');
    }
    // (the helpers fetched with the way of working: `vchrun` holds the masks in Maximum quality whoever fetched the guide)
    let out = out.replace("/v.sh?{CQ}", if is_calidad(modo) { "/v.sh?{CQ}&modo=calidad" } else { "/v.sh?{CQ}" });
    out.replace("{CQ}", &cq).replace("{BASE}", base).replace("{COUNT}", &pages.len().to_string()).replace("{LIST}", &list).replace("{CH}", &q.ch).replace("{P}", &q.p).replace("{LANG}", base_lang)
}

/// `GET /?p=&ch=&chapter=1&parte=&modo=[&pages=]`: the recipe, the tags, the rules and the translation's rules once, then each page's own. What nobody read yet is read now, side by side.
pub(super) async fn guide(app: &Arc<App>, who: Option<&Token>, q: &Q, full: &FullQ, base: &str) -> Result<String, ApiError> {
    let all = chapter_pages(app, q)?;
    if all.is_empty() {
        return Err(err(StatusCode::NOT_FOUND, format!("the chapter {} has no pages", q.ch)));
    }
    let (pages, unknown) = chosen(&all, &full.pages);
    let proj = library::project(&app.cfg, &q.p)?;
    let lang = proj.base_lang;
    let parte = full.parte.as_str();
    let words = !matches!(parte, "limpieza" | "clean");
    let again = who.is_some_and(|t| guide_seen(&t.id, &format!("{}/{}", q.p, q.ch), &full.modo, &format!("chapter-{parte}"))) && full.guide.is_empty();
    let mut out = if again {
        format!("# Capikoma · chapter {} of {}: {} pages\n\nThe recipe, the rules and the tags are the ones you read a moment ago; `&guide=1` gives them whole.\n\n", q.ch, q.p, pages.len())
    } else {
        recipe(base, q, &lang, app.cfg.paid_ai, &full.modo, parte, &pages)
    };
    if !unknown.is_empty() {
        out.push_str(&format!("> The chapter has no pages called {}.\n\n", unknown.join(", ")));
    }
    let Some(t) = who else { return Ok(out) };
    if let Some(why) = work_refused(app, t, &q.p) {
        return Ok(format!("> **This token can't open the work**: {why}\n\n{out}"));
    }
    let work = app.cfg.root.join(&q.p);
    let tags = crate::script::tags(&work);
    if !again || !tags_seen(&t.id, &q.p, &tags) {
        if !again {
            tags_seen(&t.id, &q.p, &tags);
        }
        out.push_str(&format!("{TAGS_HEAD}\n\n{}\n", tags_said(&tags)));
    }
    if !again {
        let rules = std::fs::read_to_string(work.join("rules.yaml")).unwrap_or_default();
        out.push_str(&format!("## The work's rules, in short (all of them: `vget rules`)\n\n{}\n{}\n\n", rules_brief(&rules, &lang, &tags), crate::projectcfg::escalado_for_agents(&app.cfg.root, &q.p)));
        // (only the page before the first asked: the rest of the chapter is being written here)
        if let Some(first) = pages.first().and_then(|pg| page_in(app, q, pg).ok()) {
            if all.first() != pages.first() {
                out.push_str(&page_around(app, &first, &lang));
            }
        }
    }
    // ---- each page's own
    let mut read = items_read(app, &q.p, &q.ch, &pages).await;
    // (null: nobody read it, it's read now; not there: it's being worked out, say so)
    let unread: Vec<String> = pages.iter().filter(|p| read.get(*p).is_some_and(Value::is_null)).cloned().collect();
    if !unread.is_empty() {
        read_them(app, &q.p, &q.ch, unread.clone()).await;
        read.extend(items_read(app, &q.p, &q.ch, &unread).await);
    }
    let still: Vec<String> = pages.iter().filter(|p| read.get(*p).is_none_or(Value::is_null)).cloned().collect();
    let notes = app.store.notes(&q.p, Some(&q.ch));
    out.push_str(if words {
        "## The pages\n\nEach item in a line: its number, the tag it takes, what the OCR read (`[?]`: unread, read it on the raw), the room at the raw's letter size (2x18: 2 lines of 18; `~`: from a shaky reading); `sign`: a piece of a sign, it takes its words; `sfx`: a sound; `column`: the raw's letters one under the other: page_auto letters the entry so, its words as one line in the guion; `unsure`: a proposal, look first: letters there take an entry like any; `lettering`: a small balloon, translate it; `in_art`: kept as drawn by the work's rules, a printed page in another script or a title on a drawn object, it stays and takes no entry (never a sound or a shout); `translate`: text, translate it; `zoom:x0,y0,x1,y1`: small letters, read them up close (`. ~/.config/capikoma/v.sh p003 && vzoom x0,y0,x1,y1 z7`).\n\n"
    } else {
        "## The pages\n\nEach item by its number; `sign`, `sfx`: a sign, a sound, each takes an entry; `unsure`: a proposal, letters there take an entry; `in_art`: kept as drawn by the work's rules, it stays.\n\n"
    });
    for pg in &pages {
        let Ok(page) = page_in(app, q, pg) else { continue };
        let state = page_state(&page, &lang, &notes);
        match read.get(pg).filter(|v| !v.is_null()) {
            Some(det) => out.push_str(&page_said(pg, &state, det, &tags, words)),
            None => out.push_str(&format!("### {pg}: {}\nstill being read\n", state_said(&state))),
        }
    }
    if !still.is_empty() {
        out.push_str(&format!("\n**Still being read: {}.** It goes on by itself: `vch` in a minute says them.\n", still.join(", ")));
    }
    Ok(out)
}

// ---- the whole guion

#[derive(Deserialize, Default)]
pub(super) struct ScriptsBody {
    #[serde(default)]
    pages: serde_json::Map<String, Value>,
    #[serde(default)]
    dry: bool,
}

/// The entries of these guions (`script_write`'s answers) that won't fit at the raw's letter height, from lettering's own planners (page.py agent-fit, a few processes side by side, no document): {page: [{n, letters, fit, of_raw}]}.
/// A page past `FIT_WAIT` or a failed call says nothing: the guion is written all the same.
pub(super) async fn fits_of(app: &Arc<App>, project: &str, chapter: &str, views: &[(String, Value)]) -> BTreeMap<String, Vec<Value>> {
    let size = views.len().div_ceil(READ_AT_ONCE).max(1);
    let mut ends = vec![];
    for part in views.chunks(size) {
        let lang = part[0].1["lang"].clone();
        let pages: serde_json::Map<String, Value> = part.iter().map(|(pg, v)| (pg.clone(), fit_entries(v))).collect();
        let (app, p, c) = (app.clone(), project.to_string(), chapter.to_string());
        ends.push(tokio::spawn(async move {
            let got = tokio::time::timeout(std::time::Duration::from_secs(FIT_WAIT), python(&app, &["agent-fit", &p, &c, "-"], Some(json!({"lang": lang, "pages": pages})))).await;
            got.ok().and_then(Result::ok).and_then(|b| serde_json::from_slice::<BTreeMap<String, Vec<Value>>>(&b).ok()).unwrap_or_default()
        }));
    }
    let mut out = BTreeMap::new();
    for e in ends {
        out.extend(e.await.unwrap_or_default());
    }
    out
}

/// A guion's entries that have an item, as agent-fit takes them.
fn fit_entries(v: &Value) -> Value {
    json!(v["entries"].as_array().into_iter().flatten().filter(|e| !e["n"].is_null()).map(|e| json!({"n": e["n"], "tag": e["tag"], "text": e["text"]})).collect::<Vec<_>>())
}

/// The fit in a guion's answer: `too_long`, a line per entry and first, where no reader misses it, and `long` on the entry.
pub(super) fn say_fit(v: &mut Value, pg: &str, fits: &[Value]) {
    if fits.is_empty() {
        return;
    }
    let mut lines = vec![];
    for f in fits {
        let said = format!("about {} of {} letters fit at the raw's size", f["fit"], f["letters"]);
        lines.push(format!("{pg} {}: {said}", f["n"]));
        for e in v["entries"].as_array_mut().into_iter().flatten().filter(|e| e["n"] == f["n"]) {
            e["long"] = json!(said);
        }
    }
    if let Value::Object(m) = v {
        let mut out = serde_json::Map::new();
        out.insert("too_long".into(), json!(lines));
        out.append(m);
        *m = out;
    }
}

/// What a page's guion answer has that needs a change, nothing else: None when it's fine. `why`, `unknown`, `accents` of its entries, the items that take an entry and got none.
pub(super) fn needs_change(v: &Value) -> Option<Value> {
    let mut out = serde_json::Map::new();
    for k in ["too_long", "checks", "notice", "relinked", "without_entry", "replaced"] {
        if v[k].as_array().is_some_and(Vec::is_empty) || v[k].is_null() {
            continue;
        }
        out.insert(k.to_string(), v[k].clone());
    }
    let entries = v["entries"].as_array().cloned().unwrap_or_default();
    let nowhere: Vec<Value> = entries.iter().filter(|e| e["n"].is_null() && e["layer"].is_null()).map(|e| json!({"text": e["text"], "why": e["why"]})).collect();
    if !nowhere.is_empty() {
        out.insert("went_nowhere".into(), json!(nowhere));
    }
    let of_entry = |k: &str| -> Vec<Value> { entries.iter().filter(|e| !e[k].is_null()).map(|e| json!({"n": e["n"], "tag": e["tag"], "says": e[k]})).collect() };
    let (unknown, accents) = (of_entry("unknown"), of_entry("accents"));
    if !unknown.is_empty() {
        out.insert("unknown_tags".into(), json!(unknown));
    }
    if !accents.is_empty() {
        out.insert("accents".into(), json!(accents));
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

/// `PUT chapter/script`, `{"pages":{"p001":{"text":"TEXTO: …","pins":[1]}},"dry":bool}` (a page's text alone: its entries keep their pins): `script_write` per page, one answer with only what needs a change.
pub(super) async fn scripts_put(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<ScriptsBody>) -> R {
    let all = chapter_pages(&app, &q)?;
    if b.pages.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, r#"{"pages":{"p001":{"text":"TEXTO: …\n\nGRITO: …","pins":[1,2]},"p002":{"text":"…","pins":[…]}},"dry":false}"#));
    }
    let unknown: Vec<&String> = b.pages.keys().filter(|k| !all.contains(k)).collect();
    let names: Vec<String> = all.iter().filter(|p| b.pages.contains_key(*p)).cloned().collect();
    // (a pin needs the items' order: an entry of a page nobody read would go nowhere)
    let unread = |names: &[String]| -> Vec<String> { names.iter().filter(|pg| page_in(&app, &q, pg).is_ok_and(|p| !order_written(&p))).cloned().collect() };
    let first = unread(&names);
    if !first.is_empty() {
        read_them(&app, &q.p, &q.ch, first.clone()).await;
    }
    let still = unread(&first);
    let by = format!("agente:{}", t.name);
    let mut pages = serde_json::Map::new();
    let (mut written, mut failed, mut views) = (vec![], vec![], vec![]);
    for pg in names.iter().filter(|p| !still.contains(*p)) {
        let page = page_in(&app, &q, pg)?;
        // (its text alone, {text, pins, replace?}, or {ops}: entries changed one by one)
        let ops = serde_json::from_value::<Vec<crate::script::EntryOp>>(b.pages[pg]["ops"].clone());
        let wrote = if !b.pages[pg]["ops"].is_null() {
            match ops {
                Ok(ops) => crate::projectcfg::script_entries(&app, &page, "", &ops, b.dry, &by),
                Err(e) => Err(err(StatusCode::BAD_REQUEST, format!(r#"a page's ops: [{{"op":"set","entry":3,"text":"…"}},{{"op":"add","item":7,"text":"…"}},{{"op":"remove","entry":5}}]: {e}"#))),
            }
        } else {
            let (text, pins) = match &b.pages[pg] {
                Value::String(t) => (Some(t.clone()), Ok(None)),
                v => (v["text"].as_str().map(str::to_string), serde_json::from_value::<Option<Vec<Option<u64>>>>(v["pins"].clone())),
            };
            let (Some(text), Ok(pins)) = (text, pins) else {
                pages.insert(pg.clone(), json!({"error": r#"a page's guion is its text, a string, {"text":"…","pins":[3,null,…]}, or {"ops":[…]}"#}));
                failed.push(pg.clone());
                continue;
            };
            let body = crate::projectcfg::ScriptBody { text: Some(text), pins, dry: b.dry, replace: b.pages[pg]["replace"] == json!(true), ..Default::default() };
            crate::projectcfg::script_write(&app, &page, "", body, &by)
        };
        match wrote {
            Ok(Json(v)) => {
                written.push(pg.clone());
                views.push((pg.clone(), v));
            }
            Err(e) => {
                pages.insert(pg.clone(), json!({"error": e.1}));
                failed.push(pg.clone());
            }
        }
    }
    let fits = fits_of(&app, &q.p, &q.ch, &views).await;
    for (pg, mut v) in views {
        say_fit(&mut v, &pg, fits.get(&pg).map_or(&[], Vec::as_slice));
        if let Some(say) = needs_change(&v) {
            pages.insert(pg, say);
        }
    }
    let mut v = json!({"written": written.len(), "fine": written.len().saturating_sub(pages.len()), "pages": pages});
    if b.dry {
        v["dry"] = json!("nothing was written: the same call without `dry` writes it");
    }
    if !unknown.is_empty() {
        v["no_such_page"] = json!(unknown);
    }
    if !still.is_empty() {
        v["still_being_read"] = json!(still);
        v["said"] = json!("those pages aren't read yet, so nothing of theirs was written: put them again in a minute");
    }
    Ok(Json(v))
}

/// `GET chapter/sheet`, `&view=` (the base language's when not said), `&w=` (`SHEET_W`): every page of the chapter small, in one picture, in order, left to right: one cheap look at all of them.
pub(super) async fn sheet(State(app): S, Query(q): Query<Q>) -> Result<Response, ApiError> {
    let all = chapter_pages(&app, &q)?;
    let view = if q.view.is_empty() { crate::projectcfg::lang_of(&app, &q.p, "")? } else { q.view.clone() };
    let pages = all.iter().map(|pg| page_in(&app, &q, pg)).collect::<Result<Vec<_>, _>>()?;
    let width = if q.w == 0 { SHEET_W } else { q.w.clamp(400, 4000) };
    let bytes = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
        anyhow::ensure!(!pages.is_empty(), "no pages");
        let cols = sheet_cols(pages.len());
        let (tw, th) = (width / cols, width * 3 / (2 * cols));
        let small = |p: &Page| p.layer(&view).or_else(|| p.layer("raw")).and_then(|f| image::open(f).ok()).map(|im| im.thumbnail(tw - 4, th - 4).to_rgb8());
        let small = &small;
        let shots: Vec<Option<image::RgbImage>> = std::thread::scope(|s| {
            let ends: Vec<_> = pages.chunks(pages.len().div_ceil(READ_AT_ONCE)).map(|part| s.spawn(move || part.iter().map(small).collect::<Vec<_>>())).collect();
            ends.into_iter().flat_map(|e| e.join().unwrap_or_default()).collect()
        });
        let mut out = image::RgbImage::from_pixel(cols * tw, (shots.len() as u32).div_ceil(cols) * th, image::Rgb([96, 96, 96]));
        for (i, im) in shots.iter().enumerate() {
            if let Some(im) = im {
                image::imageops::overlay(&mut out, im, i64::from((i as u32 % cols) * tw + 2), i64::from((i as u32 / cols) * th + 2));
            }
        }
        let mut buf = std::io::Cursor::new(vec![]);
        out.write_to(&mut buf, image::ImageFormat::Jpeg)?;
        Ok(buf.into_inner())
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?
    .map_err(|e| err(StatusCode::NOT_FOUND, format!("{e:#}")))?;
    Ok(([(header::CONTENT_TYPE, "image/jpeg"), (header::CACHE_CONTROL, "no-store")], bytes).into_response())
}

/// A sheet's width, px: what a model's picture keeps of its long side.
const SHEET_W: u32 = 1568;

/// Columns that make a sheet of tall pages about square.
fn sheet_cols(pages: usize) -> u32 {
    ((pages as f64 * 1.5).sqrt().ceil() as u32).max(1)
}

// ---- the tools on every page

#[derive(Deserialize, Default)]
pub(super) struct ToolsBody {
    #[serde(default)]
    tool: String,
    /// `"all"`, or a list of names.
    #[serde(default)]
    pages: Value,
    /// What every page's call takes besides (`retype`, `letter_height`…).
    #[serde(default)]
    input: Value,
}

/// The tool's input on a page of a chapter: clean_items takes every item and queues its sure masks, the call no page's agent makes by hand here.
/// In Máxima calidad (`calidad`) page_auto's and clean_items' Manga LaMa masks are held for the agent's look (`vchmasks`), not queued.
fn input_of(tool: &str, given: &Value, calidad: bool) -> Value {
    let mut i = if given.is_object() { given.clone() } else { json!({}) };
    if tool == "clean_items" {
        if i["items"].is_null() {
            i["items"] = json!("all");
        }
        i["queue"] = json!(true);
    }
    if calidad && matches!(tool, "page_auto" | "clean_items") {
        i["hold"] = json!(true);
    }
    i
}

/// Whether a `modo` is Máxima calidad.
pub(super) fn is_calidad(modo: &str) -> bool {
    matches!(modo, "calidad" | "quality")
}

/// How long a held mask waits for its agent: then it is queued as it is (maskcheck.HELD_WAIT), so a person's page never waits forever.
pub(super) const HELD_WAIT_S: u64 = 15 * 60;

/// The page's Manga LaMa masks held for a look (Máxima calidad), their ids in order.
pub(super) fn held_of(page: &Page) -> Vec<String> {
    let p = page.dir.join(".capikoma").join("aimask").join(&page.chapter).join(format!("{}.json", page.page));
    let d: Value = std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let mut ids: Vec<(u64, String)> = d["masks"]
        .as_object()
        .into_iter()
        .flat_map(|m| m.values())
        .filter(|m| m["state"] == "draft" && m["held"] == true)
        .filter_map(|m| m["id"].as_str().map(|id| (id.trim_start_matches('m').parse().unwrap_or(0), id.to_string())))
        .collect();
    ids.sort();
    ids.into_iter().map(|(_, id)| id).collect()
}

/// The held masks of `d` (the page's aimask file) an item has a newer mask for, of any state: an earlier try's draft,
/// a duplicate of what's queued since; and those the same as a queued one (`same_mask`), made before or after it.
/// Queued at `done`, they ran Manga LaMa again over cleans already made (una obra de prueba: 15 of them at the chapter's end).
fn stale_held(d: &Value) -> Vec<String> {
    let all: Vec<&Value> = d["masks"].as_object().into_iter().flat_map(|m| m.values()).collect();
    let mut out: Vec<String> = all
        .iter()
        .filter(|m| m["state"] == "draft" && m["held"] == true)
        .filter(|m| all.iter().any(|o| o["id"] != m["id"] && (m["n"].is_u64() && o["n"] == m["n"] && o["at"].as_u64().unwrap_or(0) > m["at"].as_u64().unwrap_or(0) || o["state"] == "queued" && same_mask(o, m))))
        .filter_map(|m| m["id"].as_str().map(str::to_string))
        .collect();
    out.sort_by_key(|id| id.trim_start_matches('m').parse::<u64>().unwrap_or(0));
    out
}

/// Whether two mask records are the same mask: its crop at the same place and as many pixels, 2% apart at most (a
/// try made again over what's queued already, whatever its item).
fn same_mask(a: &Value, b: &Value) -> bool {
    let (pa, pb) = (a["px"].as_u64().unwrap_or(0), b["px"].as_u64().unwrap_or(0));
    ["x", "y", "w", "h"].iter().all(|k| a[*k].is_u64() && a[*k] == b[*k]) && pa.abs_diff(pb) * 50 <= pa.max(pb)
}

/// A job that queues every mask still held on the page as it is (`done`, or HELD_WAIT_S after page_auto held them), the
/// stale ones (`stale_held`) thrown away first. -> (how many it queues, the stale ones' ids).
pub(super) fn release_held(app: &App, page: &Page, by: &str) -> (usize, Vec<String>) {
    let p = page.dir.join(".capikoma").join("aimask").join(&page.chapter).join(format!("{}.json", page.page));
    let d: Value = std::fs::read(p).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let stale = stale_held(&d);
    let n = held_of(page).len();
    if n > 0 {
        let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
        let mut calls: Vec<Value> = stale.iter().map(|id| json!({"name": "ai_mask", "input": {"mask": id, "delete": true}})).collect();
        calls.push(json!({"name": "masks_decide", "input": {"rest": "ok"}}));
        let op = json!({"op": "ai_tools", "calls": calls, "gpu_workers": pcs + browsers, "may_delete": false});
        app.queue.push_for(page, vec![Step::Edit(json!([op]))], by, None);
    }
    (n - stale.len().min(n), stale)
}

/// Every work's masks held and left alone HELD_WAIT_S (made or last changed that long ago), queued as they are: a sweep a minute from
/// the server's start, so neither a restart nor an agent that went away leaves a person's page waiting.
pub(super) fn held_sweep(app: Arc<App>) {
    tokio::spawn(async move {
        // (a page released and its job not run yet is not released again)
        let mut sent: HashMap<String, u64> = HashMap::new();
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            let (root, now) = (app.cfg.root.clone(), now_ms());
            let works = library::list_projects(&app.cfg);
            let due = tokio::task::spawn_blocking(move || held_due(&root, &works, now)).await.unwrap_or_default();
            sent.retain(|_, at| now.saturating_sub(*at) < 10 * 60_000);
            for (p, ch, pg) in due {
                let key = format!("{p}/{ch}/{pg}");
                if sent.contains_key(&key) {
                    continue;
                }
                if let Ok(page) = Page::new(&app.cfg, &p, &ch, &pg) {
                    let (queued, stale) = release_held(&app, &page, "capikoma");
                    if queued + stale.len() > 0 {
                        sent.insert(key, now);
                    }
                }
            }
        }
    });
}

/// The pages with a mask held and untouched for HELD_WAIT_S at `now` (ms), of these works.
fn held_due(root: &std::path::Path, works: &[String], now: u64) -> Vec<(String, String, String)> {
    let mut out = vec![];
    for w in works {
        let Ok(chs) = std::fs::read_dir(root.join(w).join(".capikoma").join("aimask")) else { continue };
        for ch in chs.flatten().filter(|e| e.path().is_dir()) {
            for f in std::fs::read_dir(ch.path()).into_iter().flatten().flatten() {
                let path = f.path();
                if path.extension().is_none_or(|x| x != "json") {
                    continue;
                }
                let d: Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
                let due = d["masks"].as_object().into_iter().flat_map(|m| m.values()).any(|m| m["state"] == "draft" && m["held"] == true && now.saturating_sub(m["at"].as_u64().unwrap_or(now)) >= HELD_WAIT_S * 1000);
                if due {
                    let pg = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    out.push((w.clone(), ch.file_name().to_string_lossy().to_string(), pg));
                }
            }
        }
    }
    out
}

#[derive(Deserialize, Default)]
pub(super) struct MasksQ {
    /// Some pages only, as the guide's `&pages=`.
    #[serde(default)]
    pages: String,
}

/// Pages at once making their masks' pictures.
const MASKS_AT_ONCE: usize = 4;

/// `GET chapter/masks[?pages=]`: every page's held masks in one look: per page one picture (each mask red over the raw, the raw
/// without it, the model's pieces numbered) and a line per mask with its doubts and what a rule that needs no eyes would answer.
pub(super) async fn masks(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(m): Query<MasksQ>) -> R {
    let all = chapter_pages(&app, &q)?;
    let (names, _) = chosen(&all, if m.pages.is_empty() { "all" } else { &m.pages });
    let held: Vec<Page> = names.iter().filter_map(|pg| page_in(&app, &q, pg).ok()).filter(|p| !held_of(p).is_empty()).collect();
    let mut out = serde_json::Map::new();
    let base = base_of(&app, &h);
    for chunk in held.chunks(MASKS_AT_ONCE) {
        let ends: Vec<_> = chunk
            .iter()
            .map(|page| {
                let (app, page) = (app.clone(), page.clone());
                tokio::spawn(async move {
                    let got = python(&app, &["agent-tool", &page.project, &page.chapter, &page.page], Some(json!({"name": "masks", "args": {"raw": true, "scale": 1}}))).await;
                    (page, got)
                })
            })
            .collect();
        for e in ends {
            let Ok((page, got)) = e.await else { continue };
            let mut v: Value = match got {
                Ok(b) => serde_json::from_slice(&b).unwrap_or_else(|e| json!({"error": format!("{e}")})),
                Err(e) => json!({"error": e.1}),
            };
            picture_url(&mut v, &base, &page, &t);
            out.insert(page.page.clone(), v);
        }
    }
    let count: usize = out.values().map(|v| v["masks"].as_array().map_or(0, Vec::len)).sum();
    let said = if count == 0 {
        "no mask held in these pages: nothing waits for your look".to_string()
    } else {
        format!("{count} masks held on {} pages: look at each, then decide them all in one call, `vchmasks decide.json`; nobody deciding, `vchdone` queues them, or the server {} min after each was made or last changed", out.len(), HELD_WAIT_S / 60)
    };
    Ok(Json(json!({"pages": out, "held": count, "said": said})))
}

#[derive(Deserialize, Default)]
pub(super) struct MasksBody {
    /// Each page's decisions, `{"p005":{"m3":"ok","m4":"no","m5":{"out":[7]},"rest":"ok"}}`.
    #[serde(default)]
    pages: BTreeMap<String, Value>,
}

/// `POST chapter/masks`: every page's held masks decided in one call, a job per page side by side, answered when they end: what was queued,
/// what changed (with its new picture), what was not text, what is still held.
pub(super) async fn masks_post(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(b): Json<MasksBody>) -> R {
    if b.pages.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, r#"`pages` is {"p005":{"m3":"ok","m4":"no","m5":{"out":[7]}}}: "ok" queues it for Manga LaMa, "no" is no text, a change answers its new picture; "rest":"ok" queues the page's others"#));
    }
    let all = chapter_pages(&app, &q)?;
    let mut ends = vec![];
    let mut unknown = vec![];
    for (pg, d) in b.pages {
        let Some(o) = d.as_object().filter(|_| all.contains(&pg)) else {
            unknown.push(pg);
            continue;
        };
        let page = page_in(&app, &q, &pg)?;
        let mut input = json!({"masks": o.iter().filter(|(k, _)| *k != "rest").map(|(k, v)| (k.clone(), v.clone())).collect::<serde_json::Map<_, _>>()});
        if o.get("rest").is_some_and(|r| r == "ok") {
            input["rest"] = json!("ok");
        }
        let (app, t, h) = (app.clone(), t.clone(), h.clone());
        ends.push(tokio::spawn(async move {
            let before = lama_waiting(&app, &page);
            let (pcs, browsers, _) = app.gpu.connected(Some(&page.project));
            let op = json!({"op": "ai_tools", "calls": [{"name": "masks_decide", "input": input}], "gpu_workers": pcs + browsers, "may_delete": t.may(Perm::Delete)});
            let got = with_results(&app, &page, &t, op).await;
            let v = match got {
                Ok((_, Json(mut v))) => {
                    after_tools(&app, &h, &t, &page, &before, &mut v);
                    let r = &v["results"][0];
                    if r["ok"] == true { r["result"].clone() } else if v["job"].is_null() { json!({"still_running": v}) } else { json!({"error": r["said"].clone()}) }
                }
                Err(e) => json!({"error": e.1}),
            };
            (page.page.clone(), v)
        }));
    }
    let mut out = serde_json::Map::new();
    for e in ends {
        if let Ok((pg, v)) = e.await {
            out.insert(pg, v);
        }
    }
    let still: usize = out.values().map(|v| v["held"].as_array().map_or(0, Vec::len)).sum();
    let mut v = json!({"pages": out, "still_held": still, "said": if still == 0 { "every mask decided: `vchlama` waits for Manga LaMa".to_string() } else { format!("{still} masks still held (changed ones: look at their new picture, then ok or change again, `vchmasks decide.json`)") }});
    if !unknown.is_empty() {
        v["no_such_page"] = json!(unknown);
    }
    Ok(Json(v))
}

/// Why a tool has nothing to do on a page, before any job.
fn skip_why(page: &Page, tool: &str, lang: &str, input: &Value) -> Option<String> {
    if matches!(tool, "page_auto" | "type_auto") && input["items"].is_null() && crate::script::load(page, lang).entries.is_empty() {
        return Some("no guion yet".into());
    }
    (tool == "review" && !page.psd().exists()).then(|| "no PSD yet".into())
}

/// A job's end in a page's line and its problems: what `wait` says of it. `results`: as a change answers them.
pub(super) fn row_of(j: &Job, v: &Value) -> Value {
    // (a page's fixes: several calls, what says how the page stands is the last that gives a verdict)
    let list = v["results"].as_array().map_or(&[][..], Vec::as_slice);
    let r = list.iter().rev().find(|r| r["result"]["verdict"].is_string()).unwrap_or(&v["results"][0]);
    let x = &r["result"];
    let state = match j.state {
        JobState::Done if r["ok"] == true => "done",
        JobState::Canceled => "canceled",
        _ => "failed",
    };
    let mut row = json!({"state": state, "secs": j.ended.saturating_sub(j.started) / 1000});
    if state != "done" {
        let why = j.error.clone().filter(|e| !e.is_empty()).or_else(|| r["said"].as_str().map(str::to_string)).unwrap_or_default();
        row["why"] = json!(why.chars().take(600).collect::<String>());
        return row;
    }
    for k in ["verdict", "type", "clean", "clean_pending", "rounds_left", "left", "minor", "image_url", "page_url", "dim_url", "counts", "unsure_masks", "kept_typed", "times"] {
        if !x[k].is_null() && !x[k].as_array().is_some_and(Vec::is_empty) {
            row[k] = x[k].clone();
        }
    }
    row["waiting"] = json!(x["waiting_lama"].as_array().map_or_else(|| x["queued"].as_array().map_or(0, Vec::len), Vec::len));
    if let Some(h) = x["held"].as_array().filter(|h| !h.is_empty()) {
        // (review says a held mask's item waiting: it waits for a look first, said apart)
        row["held"] = json!(h.len());
        row["waiting"] = json!(row["waiting"].as_u64().unwrap_or(0).saturating_sub(h.len() as u64));
    }
    row["version"] = v["version"].clone();
    // (art a clean took away, from any of its calls: the page has a problem until the agent takes it back)
    let damage: Vec<Value> = list.iter().filter_map(|c| c["damage"].as_array()).flatten().cloned().collect();
    if !damage.is_empty() {
        row["damage"] = json!(damage);
    }
    let refused: Vec<String> = list.iter().filter(|c| c["ok"] == false).map(|c| format!("{}: {}", c["name"].as_str().unwrap_or(""), c["said"].as_str().unwrap_or("").chars().take(280).collect::<String>())).collect();
    if !refused.is_empty() {
        row["refused"] = json!(refused);
    }
    row
}

/// A page of a run in a line.
fn line_of(pg: &str, row: Option<&Value>, job: Option<&Job>, now: u64) -> String {
    let Some(row) = row else {
        return match job {
            Some(j) if j.state == JobState::Running => format!("{pg} running {} s", now.saturating_sub(j.started) / 1000),
            Some(j) if j.finished() => format!("{pg} ending"),
            Some(_) => format!("{pg} queued"),
            None => format!("{pg} gone: nothing says how it went, `vget status` on the page"),
        };
    };
    let mut l = format!("{pg} {}", row["state"].as_str().unwrap_or(""));
    if row["state"] != "done" {
        l.push_str(&format!(": {}", row["why"].as_str().unwrap_or("")));
        return l;
    }
    if let Some(v) = row["verdict"].as_str() {
        l.push_str(&format!(" {v}"));
    } else if let Some(c) = row["counts"].as_str() {
        l.push_str(&format!(": {c}"));
    }
    let problems = row["left"].as_array().map_or(0, |a| a.iter().map(|e| e["problems"].as_array().map_or(1, Vec::len)).sum());
    if problems > 0 {
        l.push_str(&format!(", {problems} problem{}", if problems == 1 { "" } else { "s" }));
    }
    if let Some(w) = row["waiting"].as_u64().filter(|w| *w > 0) {
        l.push_str(&format!(", {w} waiting for Manga LaMa"));
    } else if row["lama_back"] == true {
        l.push_str(", its Manga LaMa came back since: `vchlama` reviews it");
    }
    if let Some(u) = row["unsure_masks"].as_array().filter(|m| !m.is_empty()) {
        l.push_str(&format!(", {} unsure masks to look at", u.len()));
    }
    if let Some(h) = row["held"].as_u64() {
        l.push_str(&format!(", {h} masks held for your look: `vchmasks`"));
    }
    if let Some(d) = row["damage"].as_array().filter(|d| !d.is_empty()) {
        let px: u64 = d.iter().filter_map(|x| x["px"].as_u64()).sum();
        let what = if d.iter().all(|x| x["kind"] == "tone") { "of a pattern flat" } else if d.iter().any(|x| x["kind"] == "tone") { "of art away or a pattern flat" } else { "of art away" };
        l.push_str(&format!(", DAMAGE: its clean took {px} px {what} in {} place{} (`damage`): take it back", d.len(), if d.len() == 1 { "" } else { "s" }));
    }
    // (a fix the page refused, ai_remove's "not queued: …": said in the line, not only at the end; the letterer read only
    // review's "its mask was made and never queued" and ran the same refused call again)
    if let Some(r) = row["refused"].as_array().filter(|r| !r.is_empty()) {
        l.push_str(&format!(", REFUSED: {}", r[0].as_str().unwrap_or("")));
        if r.len() > 1 {
            l.push_str(&format!(" (and {} more: `refused`)", r.len() - 1));
        }
    }
    l
}

/// Whether a page that came out so has something to say at the end.
fn has_problems(row: &Value) -> bool {
    row["state"] != "done" || row["refused"].is_array() || row["damage"].is_array() || row["left"].as_array().is_some_and(|l| !l.is_empty()) || row["verdict"].as_str().is_some_and(|v| v != "bueno" && v != "pendiente") || row["unsure_masks"].as_array().is_some_and(|m| !m.is_empty())
}

/// The problem pages of a finished run: their `left` with their `fix`, nothing of what came out `bueno`.
fn problems_of(pages: &[(String, Value)]) -> Value {
    let mut out = serde_json::Map::new();
    for (pg, row) in pages.iter().filter(|(_, r)| has_problems(r)) {
        let mut one = serde_json::Map::new();
        for k in ["why", "verdict", "refused", "damage", "left", "clean_pending", "rounds_left", "image_url", "page_url", "dim_url", "unsure_masks"] {
            if !row[k].is_null() {
                one.insert(k.to_string(), row[k].clone());
            }
        }
        out.insert(pg.clone(), Value::Object(one));
    }
    Value::Object(out)
}

/// `POST chapter/tools`, `{"tool":"type_auto","pages":"all"|["p001",…]}`: a job per page (a page's jobs never overlap: the queue), answered at once with the list.
pub(super) async fn tools_post(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(m): Query<ModoQ>, Json(b): Json<ToolsBody>) -> R {
    if !CHAPTER_TOOLS.contains(&b.tool.as_str()) {
        return Err(err(StatusCode::BAD_REQUEST, format!("`tool` is one of {}: a fix is a page's own call", CHAPTER_TOOLS.join(", "))));
    }
    let run = start(&app, &t, &h, &q, &b.tool, &b.pages, input_of(&b.tool, &b.input, is_calidad(&m.modo)))?;
    Ok(Json(run))
}

#[derive(Deserialize, Default)]
pub(super) struct ModoQ {
    /// The person's way of working, as the guide was asked: `calidad` holds the Manga LaMa masks for a look.
    #[serde(default)]
    pub(super) modo: String,
}

#[derive(Deserialize, Default)]
pub(super) struct FixesBody {
    /// Each page's calls, `{"p005":[{"name":…,"input":…},…]}`.
    #[serde(default)]
    pages: BTreeMap<String, Vec<Value>>,
}

/// `POST chapter/fixes`: each page's own calls, a job per page side by side, a review at the end of each, answered at once with
/// the list; `chapter/wait` says how they came out. Rounds stay per page, as a page's call spends them.
pub(super) async fn fixes_post(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Json(b): Json<FixesBody>) -> R {
    if b.pages.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "`pages` is {\"p005\":[{\"name\":\"edit_text\",\"input\":{\"n\":7,\"size\":24}}]}"));
    }
    let all = chapter_pages(&app, &q)?;
    let by = format!("agente:{}", t.name);
    let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
    let id = {
        let mut n = live().seq.lock().unwrap();
        *n += 1;
        *n
    };
    let (mut these, mut unknown) = (vec![], vec![]);
    for (said, calls) in b.pages {
        let Some(pg) = page_at(&all, &said).map(|i| all[i].clone()) else {
            unknown.push(said);
            continue;
        };
        let page = page_in(&app, &q, &pg)?;
        let mut calls = calls;
        if !calls.iter().any(|c| c["name"] == "review") {
            calls.push(json!({"name": "review"}));
        }
        let before = lama_waiting(&app, &page);
        let out = results_path(&page);
        let op = json!({"op": "ai_tools", "calls": calls, "gpu_workers": pcs + browsers, "may_delete": t.may(Perm::Delete), "out": out.to_string_lossy()});
        let job = app.queue.push_for(&page, vec![Step::Edit(json!([op]))], &by, None);
        these.push(PageRun { page: pg, job: job.id, started: now_ms(), row: None, out: out.to_string_lossy().into_owned() });
        tell(&app, &t, &page, "fixes", id, "run", None);
        tokio::spawn(finish(app.clone(), t.clone(), h.clone(), page, id, job.id, out, before));
    }
    let list: Vec<&String> = these.iter().map(|p| &p.page).collect();
    let mut v = json!({"run": id, "tool": "fixes", "pages": list, "said": format!("{} job(s) queued, side by side: `vchwait`", these.len())});
    if !unknown.is_empty() {
        v["no_such_page"] = json!(unknown);
    }
    let now = now_ms();
    {
        let mut rs = runs().lock().unwrap();
        rs.retain(|r| now.saturating_sub(r.at) < RUN_KEPT_MS);
        rs.push(Run { id, token: t.id.clone(), project: q.p.clone(), chapter: q.ch.clone(), tool: "fixes".to_string(), at: now, pages: these, headers: kept_headers(&h) });
    }
    save_runs(&app);
    Ok(Json(v))
}

fn start(app: &Arc<App>, t: &Token, h: &HeaderMap, q: &Q, tool: &str, pages: &Value, input: Value) -> Result<Value, ApiError> {
    let all = chapter_pages(app, q)?;
    let (names, unknown) = match pages {
        Value::Array(l) => chosen(&all, &l.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(",")),
        Value::String(s) => chosen(&all, s),
        _ => chosen(&all, "all"),
    };
    let lang = library::project(&app.cfg, &q.p)?.base_lang;
    let by = format!("agente:{}", t.name);
    let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
    let id = {
        let mut n = live().seq.lock().unwrap();
        *n += 1;
        *n
    };
    let mut skipped = vec![];
    let mut these = vec![];
    for pg in &names {
        let page = page_in(app, q, pg)?;
        if let Some(why) = skip_why(&page, tool, &lang, &input) {
            skipped.push(json!({"page": pg, "why": why}));
            continue;
        }
        // (the same tool asked again while it runs: that job, not a second)
        let running = {
            let rs = runs().lock().unwrap();
            let on = rs.iter().filter(|r| r.token == t.id && r.tool == tool && r.project == q.p && r.chapter == q.ch).flat_map(|r| r.pages.iter()).filter(|p| p.page == *pg && p.row.is_none()).map(|p| p.job).next_back();
            on.filter(|j| app.queue.get(*j).is_some_and(|j| !j.finished()))
        };
        if let Some(job) = running {
            let out = runs().lock().unwrap().iter().flat_map(|r| r.pages.iter()).find(|p| p.job == job).map(|p| p.out.clone()).unwrap_or_default();
            these.push(PageRun { page: pg.clone(), job, started: now_ms(), row: None, out });
            continue;
        }
        let before = lama_waiting(app, &page);
        let out = results_path(&page);
        let op = json!({"op": "ai_tools", "calls": [{"name": tool, "input": input}], "gpu_workers": pcs + browsers, "may_delete": t.may(Perm::Delete), "out": out.to_string_lossy()});
        // (a page with no PSD yet makes it first, in the same job: the call never waits for it)
        let mut steps = vec![];
        if !page.psd().exists() {
            steps.push(Step::Init);
        }
        steps.push(Step::Edit(json!([op])));
        let job = app.queue.push_for(&page, steps, &by, None);
        these.push(PageRun { page: pg.clone(), job: job.id, started: now_ms(), row: None, out: out.to_string_lossy().into_owned() });
        tell(app, t, &page, tool, id, "run", None);
        tokio::spawn(finish(app.clone(), t.clone(), h.clone(), page, id, job.id, out, before));
    }
    let list: Vec<&String> = these.iter().map(|p| &p.page).collect();
    let mut v = json!({"run": id, "tool": tool, "pages": list, "said": format!("{} job(s) queued, side by side: `vchwait`", these.len())});
    if !skipped.is_empty() {
        v["skipped"] = json!(skipped);
    }
    if !unknown.is_empty() {
        v["no_such_page"] = json!(unknown);
    }
    let now = now_ms();
    {
        let mut rs = runs().lock().unwrap();
        rs.retain(|r| now.saturating_sub(r.at) < RUN_KEPT_MS);
        rs.push(Run { id, token: t.id.clone(), project: q.p.clone(), chapter: q.ch.clone(), tool: tool.to_string(), at: now, pages: these, headers: kept_headers(h) });
    }
    save_runs(app);
    Ok(v)
}

/// A page's job told on the page, for the people there: as a page's call is (`run_and_tell`).
fn tell(app: &App, t: &Token, page: &Page, tool: &str, id: u64, state: &str, ended: Option<&Value>) {
    let key = page.key();
    let sid = format!("{}|{key}", t.id);
    let what = match tool {
        "page_auto" => "Hace la página entera, con su capítulo: limpia, letrea, revisa y arregla",
        "type_auto" => "Tipea la página, con su capítulo: letrea, revisa y arregla",
        "clean_items" => "Limpia la página, con su capítulo",
        _ => "Revisa la página, con su capítulo",
    };
    {
        let mut ss = live().sessions.lock().unwrap();
        let s = ss.entry(sid.clone()).or_insert_with(|| Session { token: sid.clone(), key: key.clone(), id: t.id.clone(), since: now_ms(), ..Default::default() });
        (s.name, s.by, s.last, s.scope, s.what) = (t.name.clone(), t.by.clone(), now_ms(), t.scope_es(), what.to_string());
        if state == "run" {
            s.calls += 1;
        }
        if let Some(v) = ended.and_then(|r| r["verdict"].as_str()) {
            s.verdict = v.to_string();
        }
    }
    // (one row of the app's list per page of the run: its start and its end share an id)
    let row = page.page.bytes().fold(0u64, |h, b| (h * 31 + u64::from(b)) % 1000);
    let mut e = json!({"token": sid, "name": t.name, "kind": "call", "id": id * 1000 + row, "state": state, "what": what, "at": now_ms()});
    if let Some(v) = ended.and_then(|r| r["verdict"].as_str()) {
        e["verdict"] = json!(v);
    }
    emit(app, &key, e);
}

/// A page's job ended, whoever is listening: what it answers is kept (the review's word, its pictures) and the run's page told.
#[allow(clippy::too_many_arguments)]
async fn finish(app: Arc<App>, t: Token, h: HeaderMap, page: Page, run: u64, job: u64, out: std::path::PathBuf, before: std::collections::HashSet<String>) {
    let Some(mut j) = app.queue.wait(job).await else { return };
    // (killed from outside, the container out of memory with its neighbours: its PSD wasn't touched, once more on its own)
    let mut job = job;
    if j.state == JobState::Failed && j.error.as_deref().is_some_and(|e| e.contains("exit code -1")) {
        let again = app.queue.push_for(&page, j.steps.clone(), &format!("agente:{}", t.name), None);
        for p in runs().lock().unwrap().iter_mut().filter(|r| r.id == run).flat_map(|r| r.pages.iter_mut()).filter(|p| p.job == job) {
            p.job = again.id;
        }
        save_runs(&app);
        job = again.id;
        let Some(k) = app.queue.wait(job).await else { return };
        j = k;
    }
    let results: Value = std::fs::read(&out).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
    let _ = std::fs::remove_file(&out);
    let mut v = json!({"results": shape_results(&results), "job": job_json(&j)});
    after_tools(&app, &h, &t, &page, &before, &mut v);
    let (_, Json(mut v)) = with_looks(&app, &h, &t, &page, (StatusCode::OK, Json(v)));
    v["version"] = json!(version(&page));
    let row = row_of(&j, &v);
    tell(&app, &t, &page, v["results"][0]["name"].as_str().unwrap_or(""), run, if row["state"] == "done" { "ok" } else { "bad" }, Some(&row));
    for p in runs().lock().unwrap().iter_mut().filter(|r| r.id == run).flat_map(|r| r.pages.iter_mut()).filter(|p| p.job == job) {
        p.row = Some(row.clone());
    }
    save_runs(&app);
}

#[derive(Deserialize, Default)]
pub(super) struct WaitQ {
    /// Seconds to wait for all of it (at most 85).
    #[serde(default)]
    wait: u64,
    /// The run (`POST chapter/tools` said it); none: this token's last one in the chapter.
    #[serde(default)]
    run: Option<u64>,
    /// `lama`: once nothing waits, the review of the pages that had masks.
    #[serde(default)]
    review: String,
}

/// A page's row with its `waiting` as the page's pending list has it now (gpu::missing_redraws).
fn waiting_now(root: &std::path::Path, project: &str, chapter: &str, page: &str, mut row: Value) -> Value {
    if row["waiting"].as_u64().is_some_and(|w| w > 0) {
        let now = crate::gpu::missing_redraws(root, &(project.to_string(), chapter.to_string(), page.to_string())).len();
        row["waiting"] = json!(now);
        // (its verdict is of before: said, so the agent reviews it again instead of waiting on a queue that's empty)
        if now == 0 {
            row["lama_back"] = json!(true);
        }
    }
    row
}

/// A run as `wait` answers it, and whether it ended.
fn run_said(app: &App, id: u64, base: Option<Value>) -> Option<(Value, bool)> {
    let rs = runs().lock().unwrap();
    let r = rs.iter().find(|r| r.id == id)?;
    let now = now_ms();
    // (what waits for Manga LaMa as it is now, not as the job's end saw it: a page said "1 waiting for Manga LaMa" long
    // after its fragment came back, while `vchlama` said 0 left, una obra de prueba p011)
    let live_rows: Vec<Option<Value>> = r.pages.iter().map(|p| p.row.clone().map(|row| waiting_now(&app.cfg.root, &r.project, &r.chapter, &p.page, row))).collect();
    let lines: Vec<String> = r.pages.iter().zip(&live_rows).map(|(p, row)| line_of(&p.page, row.as_ref(), app.queue.get(p.job).as_ref(), now)).collect();
    let ended = r.pages.iter().all(|p| p.row.is_some() || app.queue.get(p.job).is_none());
    let count = |w: &str| r.pages.iter().filter(|p| p.row.as_ref().is_some_and(|x| x["state"] == w)).count();
    let waiting = r.pages.iter().filter(|p| p.row.is_none() && app.queue.get(p.job).is_some_and(|j| j.state == JobState::Queued)).count();
    let mut v = base.unwrap_or_else(|| json!({}));
    v["run"] = json!(id);
    v["tool"] = json!(r.tool);
    v["all_done"] = json!(ended);
    v["counts"] = json!({"done": count("done"), "failed": count("failed") + count("canceled"), "queued": waiting, "running": r.pages.len() - count("done") - count("failed") - count("canceled") - waiting});
    v["pages"] = json!(lines);
    // (the pages this run didn't finish, by name: whatever ended them, the agent knows which to run again)
    let unfinished: Vec<&str> = r.pages.iter().filter(|p| p.row.as_ref().is_none_or(|x| x["state"] != "done")).map(|p| p.page.as_str()).collect();
    if ended && !unfinished.is_empty() {
        v["unfinished"] = json!(unfinished);
        let again = if r.tool == "fixes" { "`vchfix` with their fixes runs them again".to_string() } else { format!("`vchrun {} {}` runs them again", r.tool, unfinished.join(",")) };
        v["unfinished_said"] = json!(format!("{} page(s) not finished: {again}", unfinished.len()));
    }
    if ended {
        let rows: Vec<(String, Value)> = r.pages.iter().filter_map(|p| p.row.clone().map(|x| (p.page.clone(), x))).collect();
        v["bueno"] = json!(rows.iter().filter(|(_, x)| x["verdict"] == "bueno").count());
        v["left"] = problems_of(&rows);
        v["left_said"] = json!("only the pages with problems, each `fix` the exact call, all of them in one `vchfix fix.json`");
        v["took"] = took_of(&rows);
    }
    Some((v, ended))
}

/// Where a run's time went, in seconds, summed over its pages (each page's `times`, `secs` its job): for whoever looks at a run later; one line.
fn took_of(rows: &[(String, Value)]) -> Value {
    let mut steps: BTreeMap<String, f64> = BTreeMap::new();
    for (_, r) in rows {
        for (k, x) in r["times"].as_object().into_iter().flatten() {
            *steps.entry(k.clone()).or_default() += x.as_f64().unwrap_or(0.0);
        }
    }
    let secs: Vec<u64> = rows.iter().filter_map(|(_, r)| r["secs"].as_u64()).collect();
    json!({"job_secs_sum": secs.iter().sum::<u64>(), "job_secs_most": secs.iter().max(), "steps": steps.into_iter().map(|(k, x)| (k, x.round() as u64)).collect::<BTreeMap<_, _>>()})
}

/// What's left for Manga LaMa on these pages, in a word each.
fn lama_said(app: &App, q: &Q, pages: &[String]) -> Value {
    let mut lines = vec![];
    let mut left = 0;
    for pg in pages {
        let Ok(page) = page_in(app, q, pg) else { continue };
        let states = fragment_states(app, &page);
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        for f in &states {
            *by.entry(f["state"].as_str().unwrap_or("")).or_default() += 1;
        }
        let waits: usize = ["queued", "on a PC", "arrived"].iter().filter_map(|k| by.get(k)).sum();
        left += waits;
        if !states.is_empty() {
            lines.push(format!("{pg} {}", by.iter().map(|(k, n)| format!("{n} {k}")).collect::<Vec<_>>().join(", ")));
        }
    }
    let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
    let mut v = json!({"pc_connected": pcs + browsers > 0, "workers": pcs + browsers, "fragments_left": left, "pages": lines});
    if left > 0 {
        // (nobody to run it, and the paid redraw there: two ways that differ, the person's to choose)
        let ask = if app.cfg.paid_ai { format!(" Two ways now differ in result and cost: ask your person once with `preguntar` (options: wait for a PC of the team; Relleno generativo now on those {left} zone(s), paid from the scan's balance; `cautious`: wait), go on with what needs no GPU, and do what they answer") } else { String::new() };
        v["said"] = json!(if pcs + browsers == 0 { format!("{NO_WORKER}.{ask}") } else { format!("{left} fragment(s) still on their way: again, it answers as soon as they're in") });
    }
    v
}

/// `GET chapter/wait?run=&wait=`: a line per page; when all are done, only the problem pages' `left`, with their `fix`.
pub(super) async fn wait(State(app): S, Agent(t): Agent, Query(q): Query<Q>, Query(w): Query<WaitQ>) -> R {
    let pages = chapter_pages(&app, &q)?;
    let id = w.run.or_else(|| runs().lock().unwrap().iter().rev().find(|r| r.token == t.id && r.project == q.p && r.chapter == q.ch).map(|r| r.id));
    let Some(id) = id else {
        return Ok(Json(json!({"all_done": true, "pages": lines_now(&app, &q, &pages), "said": "no run of yours in this chapter is known here (one older than 6 hours is forgotten): where each page stands"})));
    };
    let until = std::time::Instant::now() + std::time::Duration::from_secs(w.wait.min(CALL_WAIT));
    loop {
        let Some((v, ended)) = run_said(&app, id, None) else {
            return Err(err(StatusCode::NOT_FOUND, format!("no run {id} (one older than 6 hours is forgotten): `vchrun` asks again, and a page's job ended goes on saying how it went in `vstat`")));
        };
        if ended || std::time::Instant::now() >= until {
            return Ok(Json(with_lama(&app, &q, &pages, v, ended)));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

/// A run's answer with what waits for Manga LaMa, said once its pages ended: no second call to find a PC is missing.
fn with_lama(app: &App, q: &Q, pages: &[String], mut v: Value, ended: bool) -> Value {
    if ended {
        let l = lama_said(app, q, pages);
        if l["fragments_left"].as_u64().unwrap_or(0) > 0 {
            v["lama"] = l;
        }
    }
    v
}

/// Where each page stands, a line each, with no run to go by.
fn lines_now(app: &App, q: &Q, pages: &[String]) -> Vec<String> {
    let lang = library::project(&app.cfg, &q.p).map(|p| p.base_lang).unwrap_or_else(|_| "es".into());
    let notes = app.store.notes(&q.p, Some(&q.ch));
    pages.iter().filter_map(|pg| page_in(app, q, pg).ok().map(|p| format!("{pg}: {}", state_said(&page_state(&p, &lang, &notes))))).collect()
}

/// Whether the page's masks were ever queued: only those pages have a landing to review.
fn had_masks(page: &Page) -> bool {
    !ai_masks(page, 200).iter().all(|m| m["state"] == "draft")
}

/// Whether review's last word on a page predates what landed.
fn review_stale(page: &Page) -> bool {
    let last = last_review(page);
    last.is_null() || last["version"] != json!(version(page)) || last["verdict"] == "pendiente" || last["waiting_lama"].as_array().is_some_and(|w| !w.is_empty())
}

/// `GET chapter/lama?wait=&review=1`: one wait for the chapter's Manga LaMa, said at once with no PC; once nothing waits, the pages that had masks reviewed side by side, answered as `wait`.
pub(super) async fn lama_all(State(app): S, Agent(t): Agent, h: HeaderMap, Query(q): Query<Q>, Query(w): Query<WaitQ>) -> R {
    let pages = chapter_pages(&app, &q)?;
    let t0 = std::time::Instant::now();
    let until = t0 + std::time::Duration::from_secs(w.wait.min(CALL_WAIT));
    loop {
        let left: usize = pages.iter().filter_map(|pg| page_in(&app, &q, pg).ok()).map(|p| waiting_lama(&p, 1.0).len()).sum();
        let (pcs, browsers, _) = app.gpu.connected(Some(&q.p));
        if left == 0 || pcs + browsers == 0 || std::time::Instant::now() >= until {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
    }
    let mut v = lama_said(&app, &q, &pages);
    v["waited_s"] = json!(t0.elapsed().as_secs());
    if v["fragments_left"].as_u64().unwrap_or(1) > 0 {
        if let Some(p) = pages.iter().filter_map(|pg| page_in(&app, &q, pg).ok()).next().filter(|_| v["pc_connected"] == true) {
            v["eta"] = lama_eta(&app, &p, v["workers"].as_u64().unwrap_or(1) as usize);
        }
        return Ok(Json(v));
    }
    v["done"] = json!(true);
    if matches!(w.review.as_str(), "" | "0" | "false") {
        return Ok(Json(v));
    }
    // ---- the review, side by side, once per what landed: the same call again finds the run it started, a page's job on its way or its answer still true
    let told = |pg: &str, now: u64| -> bool {
        let rs = runs().lock().unwrap();
        let last = rs.iter().rev().filter(|r| r.token == t.id && r.tool == "review" && r.project == q.p && r.chapter == q.ch).flat_map(|r| r.pages.iter()).find(|p| p.page == pg);
        last.is_some_and(|p| p.row.as_ref().map_or_else(|| app.queue.get(p.job).is_some(), |r| r["version"] == json!(now)))
    };
    let need: Vec<Value> = pages
        .iter()
        .filter(|pg| page_in(&app, &q, pg).is_ok_and(|p| had_masks(&p) && review_stale(&p) && !told(pg, version(&p))))
        .map(|pg| json!(pg))
        .collect();
    let started = if need.is_empty() { None } else { start(&app, &t, &h, &q, "review", &Value::Array(need), json!({}))?["run"].as_u64() };
    let id = started.or_else(|| runs().lock().unwrap().iter().rev().find(|r| r.token == t.id && r.tool == "review" && r.project == q.p && r.chapter == q.ch).map(|r| r.id));
    let Some(id) = id else {
        v["said"] = json!("no page of this chapter had a mask: nothing to review");
        return Ok(Json(v));
    };
    loop {
        let Some((got, ended)) = run_said(&app, id, Some(v.clone())) else { return Ok(Json(v)) };
        if ended || std::time::Instant::now() >= until {
            return Ok(Json(got));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(l: &[&str]) -> Vec<String> {
        l.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn a_fit_is_a_line_first_and_on_its_entry() {
        let mut v = json!({"text": "x", "entries": [{"n": 10, "text": "UNA"}, {"n": 11, "text": "OTRA"}]});
        say_fit(&mut v, "p015", &[]);
        assert!(v.get("too_long").is_none(), "{v}");
        say_fit(&mut v, "p015", &[json!({"n": 10, "letters": 14, "fit": 9})]);
        assert_eq!(v["too_long"], json!(["p015 10: about 9 of 14 letters fit at the raw's size"]));
        assert_eq!(v.as_object().unwrap().keys().next().unwrap(), "too_long", "first, where no reader misses it");
        assert_eq!(v["entries"][0]["long"], "about 9 of 14 letters fit at the raw's size");
        assert!(v["entries"][1].get("long").is_none(), "{v}");
        assert_eq!(fit_entries(&json!({"entries": [{"n": null, "tag": "TEXTO", "text": "A"}, {"n": 2, "tag": "GRITO", "text": "B", "id": "e2"}]})), json!([{"n": 2, "tag": "GRITO", "text": "B"}]));
    }

    #[test]
    fn a_sheet_of_tall_pages_is_about_square() {
        assert_eq!(sheet_cols(1), 2);
        assert_eq!(sheet_cols(20), 6);
        assert_eq!(sheet_cols(40), 8);
    }

    #[test]
    fn pages_are_said_by_name_or_range_in_the_chapters_order() {
        let all = names(&["p001", "p002", "p003", "Scan 02", "p005"]);
        assert_eq!(chosen(&all, "all").0, all);
        assert_eq!(chosen(&all, "").0, all);
        assert_eq!(chosen(&all, "p003, p001").0, names(&["p001", "p003"]), "the chapter's order, not the asker's");
        assert_eq!(chosen(&all, "p002..Scan 02").0, names(&["p002", "p003", "Scan 02"]));
        assert_eq!(chosen(&all, "Scan 02..p002").0, names(&["p002", "p003", "Scan 02"]));
        let (got, no) = chosen(&all, "p001,p999,p002..p888");
        assert_eq!((got, no), (names(&["p001"]), names(&["p999", "p002..p888"])));
    }

    #[test]
    fn long_page_names_by_index_or_their_end() {
        // (the letterer's chapter: 38 pages named after the PDF they came from)
        let all: Vec<String> = (1..=38).map(|n| format!("pdfcoffee.com_supes-images-{n}")).collect();
        assert_eq!(chosen(&all, "#3..#38").0, all[2..].to_vec());
        assert_eq!(chosen(&all, "#1,#38").0, vec![all[0].clone(), all[37].clone()]);
        assert_eq!(chosen(&all, "images-3..images-5").0, all[2..5].to_vec());
        // (`3` is the end of …-3 only, not of …-13, …-23, …-33)
        assert_eq!(chosen(&all, "3").0, vec![all[2].clone()]);
        assert_eq!(chosen(&all, "3..5").0, all[2..5].to_vec());
        let (got, no) = chosen(&all, "#0,#39,p003..p038");
        assert!(got.is_empty());
        assert_eq!(no, names(&["#0", "#39", "p003..p038"]));
        // (an end that several share says no page)
        let two = names(&["cap1-final", "cap2-final"]);
        assert_eq!(chosen(&two, "final"), (vec![], names(&["final"])));
    }

    #[test]
    fn an_item_in_a_line_says_only_what_it_is() {
        let tags: Vec<crate::script::Tag> = serde_json::from_value(json!([{"name": "GRITO", "role": "shout"}])).unwrap();
        let it = json!({"n": 3, "kind": "balloon", "text": "HEY, WHAT IS IT NOW? I KNEW IT", "room": {"lines": 2, "chars": 18}, "font_hint": {"role": "shout"}, "hint": {"letter_height": 40}, "text_box": [1, 2, 30, 40], "box": [0, 0, 50, 50]});
        assert_eq!(item_line(&it, &tags, Some((1000, 1400)), true), "3 GRITO \"HEY, WHAT IS IT NOW? I KNEW IT\" 2x18");
        // (small letters and a word no one read say where to look; what a clean doesn't need isn't there)
        let small = json!({"n": 4, "text": "a", "hint": {"letter_height": 8}, "text_box": [1.4, 2, 30, 40], "sure": false, "sfx": true});
        assert_eq!(item_line(&small, &tags, Some((1000, 1400)), true), "4 \"a\" sfx unsure zoom:1,2,30,40");
        assert_eq!(item_line(&small, &tags, Some((1000, 1400)), false), "4 sfx unsure");
        let with_sound: Vec<crate::script::Tag> = serde_json::from_value(json!([{"name": "GRITO", "role": "shout"}, {"name": "SFX", "role": "sound"}])).unwrap();
        assert_eq!(item_line(&small, &with_sound, Some((1000, 1400)), true), "4 SFX \"a\" sfx unsure zoom:1,2,30,40", "a sound takes the sound tag");
        let art = json!({"n": 5, "text": "LOGO", "in_art": "logo", "hint": {"letter_height": 8}, "text_box": [1, 2, 3, 4]});
        assert_eq!(item_line(&art, &tags, None, true), "5 \"LOGO\" in_art:logo", "no entry, no reason to read it up close");
    }

    #[test]
    fn a_held_draft_an_item_has_a_newer_mask_for_is_stale() {
        let d = json!({"masks": {
            "m1": {"id": "m1", "n": 3, "state": "draft", "held": true, "at": 100},
            "m2": {"id": "m2", "n": 3, "state": "queued", "at": 200},
            "m3": {"id": "m3", "n": 5, "state": "draft", "held": true, "at": 100},
            "m4": {"id": "m4", "n": 5, "state": "draft", "held": true, "at": 300},
            "m5": {"id": "m5", "n": 7, "state": "draft", "held": true, "at": 400},
            "m6": {"id": "m6", "n": 7, "state": "queued", "at": 50},
            "m7": {"id": "m7", "n": null, "state": "draft", "held": true, "at": 1}}});
        // (an older try under a queued one, the older of two held for one item; never the newest, nor one with no item)
        assert_eq!(stale_held(&d), vec!["m1", "m3"]);
        // (a try made again after its queued twin, the same crop and pixels: stale too; one a little bigger is a new try)
        let twin = json!({"masks": {
            "m1": {"id": "m1", "n": 3, "state": "queued", "at": 100, "x": 10, "y": 20, "w": 30, "h": 40, "px": 1000},
            "m2": {"id": "m2", "n": 3, "state": "draft", "held": true, "at": 200, "x": 10, "y": 20, "w": 30, "h": 40, "px": 1010},
            "m3": {"id": "m3", "n": null, "state": "draft", "held": true, "at": 300, "x": 10, "y": 20, "w": 30, "h": 40, "px": 1000},
            "m4": {"id": "m4", "n": 4, "state": "draft", "held": true, "at": 400, "x": 10, "y": 20, "w": 30, "h": 40, "px": 1100}}});
        assert_eq!(stale_held(&twin), vec!["m2", "m3"]);
    }

    #[test]
    fn a_pages_wait_for_manga_lama_is_as_it_is_now() {
        let root = std::env::temp_dir().join(format!("capikoma-waitnow-{}", std::process::id()));
        let list = root.join("w/.capikoma/pending/c1");
        std::fs::create_dir_all(&list).unwrap();
        let row = json!({"state": "done", "verdict": "no", "waiting": 1});
        // (nothing pending any more: the fragment came back after the job's end)
        assert_eq!(line_of("p011", Some(&waiting_now(&root, "w", "c1", "p011", row.clone())), None, 0), "p011 done no, its Manga LaMa came back since: `vchlama` reviews it");
        std::fs::write(list.join("p011.json"), r#"[{"name": "fragment_3_1"}]"#).unwrap();
        assert_eq!(line_of("p011", Some(&waiting_now(&root, "w", "c1", "p011", row)), None, 0), "p011 done no, 1 waiting for Manga LaMa");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_mask_held_and_left_alone_is_due_for_the_sweep() {
        let root = std::env::temp_dir().join(format!("held-due-{}", std::process::id()));
        let at = |w: &str, pg: &str, masks: Value| {
            let d = root.join(w).join(".capikoma/aimask/t01");
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(format!("{pg}.json")), json!({"next": 3, "masks": masks}).to_string()).unwrap();
        };
        let now = 10 * HELD_WAIT_S * 1000;
        at("a", "p001", json!({"m1": {"state": "draft", "held": true, "at": now - HELD_WAIT_S * 1000 - 1}}));
        at("a", "p002", json!({"m1": {"state": "draft", "held": true, "at": now - 60_000}, "m2": {"state": "queued", "held": true, "at": 0}}));
        at("a", "p003", json!({"m1": {"state": "draft", "at": 0}}));
        at("b", "p001", json!({"m1": {"state": "draft", "held": true, "at": 0}}));
        let due = held_due(&root, &["a".to_string()], now);
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(due, vec![("a".to_string(), "t01".to_string(), "p001".to_string())], "only a held draft left alone that long, in the works asked");
    }

    #[test]
    fn a_word_drawn_letter_by_letter_is_said_in_reading_order() {
        // (FP p017: B L A M across the panel, items 6 5 4 3; a balloon and a read sound apart)
        let items = json!([
            {"n": 1, "kind": "balloon", "text": "OH", "text_box": [1335, 353, 1437, 473]},
            {"n": 3, "sfx": true, "text": "[?]", "text_box": [1302, 1168, 1454, 1349]},
            {"n": 4, "sfx": true, "text": "[?]", "text_box": [1156, 924, 1331, 1268]},
            {"n": 5, "sfx": true, "text": "[?]", "text_box": [278, 1184, 329, 1345]},
            {"n": 6, "sfx": true, "text": "[?]", "text_box": [37, 901, 207, 1440]},
            {"n": 7, "sfx": true, "text": "GRUNGH", "text_box": [833, 2249, 1070, 2411]},
            {"n": 8, "sfx": true, "text": "[?]", "text_box": [900, 2600, 980, 2700]}
        ]);
        assert_eq!(letter_rows(items.as_array().unwrap()), vec![vec![6, 5, 4, 3]]);
        let said = page_said("p017", &json!({}), &json!({"items": items}), &[], true);
        assert!(said.contains("items 6, 5, 4, 3: one word drawn letter by letter"), "{said}");
        assert!(!page_said("p017", &json!({}), &json!({"items": items}), &[], false).contains("letter by letter"));
    }

    #[test]
    fn a_pages_state_says_what_it_has() {
        assert_eq!(state_said(&json!({"guion": 0, "typed": 0, "cleaned": 0, "waiting_lama": 0, "open_notes": 0, "reviewed": null})), "nothing yet");
        assert_eq!(state_said(&json!({"guion": 7, "typed": 7, "cleaned": 0, "waiting_lama": 2, "open_notes": 1, "reviewed": "no"})), "guion 7, typed 7, waiting LaMa 2, open notes 1, review no");
    }

    #[test]
    fn a_guions_answer_keeps_only_what_needs_a_change() {
        let fine = json!({"text": "x", "version": 3, "entries": [{"id": 1, "text": "HOLA", "n": 1, "tag": "TEXTO", "layer": null, "room": "2 lines of 9"}], "items": [], "unplaced": [1], "followed": [], "without_entry": []});
        assert_eq!(needs_change(&fine), None, "a page that's right says nothing");
        let bad = json!({"too_long": ["p001 1: about 9 of 14 letters fit at the raw's size"], "checks": [{"item": 1, "kind": "english"}], "entries": [
            {"text": "X", "n": null, "layer": null, "item": 9, "why": "item 9 takes no entry", "tag": "TEXTO"},
            {"text": "Y", "n": 2, "layer": null, "tag": "NOSUCH", "unknown": true},
            {"text": "camion", "n": 3, "layer": null, "tag": "TEXTO", "accents": "check its accents"}]});
        let got = needs_change(&bad).unwrap();
        assert_eq!(got["too_long"][0], "p001 1: about 9 of 14 letters fit at the raw's size");
        assert_eq!(got["checks"][0]["kind"], "english");
        assert_eq!(got["went_nowhere"][0]["why"], "item 9 takes no entry");
        assert_eq!(got["unknown_tags"][0]["tag"], "NOSUCH");
        assert_eq!(got["accents"][0]["n"], 3);
        assert!(got.get("entries").is_none());
    }

    fn job(state: JobState) -> Job {
        Job { id: 1, project: "o".into(), chapter: "t".into(), page: "p".into(), steps: vec![], current: 0, state, log: String::new(), warnings: vec![], error: None, said: false, by: "agente:x".into(), wallet: None, payer: String::new(), created: 0, started: 1000, ended: 31000, gpu: None }
    }

    #[test]
    fn a_page_comes_down_to_a_line_and_its_problems() {
        let ok = |x: Value| json!({"results": [{"ok": true, "result": x}], "version": 5});
        let good = row_of(&job(JobState::Done), &ok(json!({"verdict": "bueno", "left": [], "waiting_lama": [], "image_url": "u", "times": {"letter": 3.0}})));
        assert_eq!(line_of("p001", Some(&good), None, 0), "p001 done bueno");
        assert_eq!(good["secs"], 30);
        assert!(!has_problems(&good));
        let bad = row_of(&job(JobState::Done), &ok(json!({"verdict": "no", "left": [{"n": 2, "problems": [{"kind": "size", "fix": "edit_text"}, {"kind": "lines", "fix": "x"}]}], "waiting_lama": [{"n": 1}], "image_url": "u", "rounds_left": 3})));
        assert_eq!(line_of("p002", Some(&bad), None, 0), "p002 done no, 2 problems, 1 waiting for Manga LaMa");
        let waiting = row_of(&job(JobState::Done), &ok(json!({"verdict": "pendiente", "left": [], "waiting_lama": [{"n": 1}]})));
        assert!(!has_problems(&waiting), "only time fixes it, and the wait says so");
        let cleaned = row_of(&job(JobState::Done), &ok(json!({"counts": "3 ok, 1 waiting_lama", "queued": [{"n": 1, "mask": "m1"}]})));
        assert_eq!(line_of("p003", Some(&cleaned), None, 0), "p003 done: 3 ok, 1 waiting_lama, 1 waiting for Manga LaMa");
        let unsure = row_of(&job(JobState::Done), &ok(json!({"counts": "3 ok", "unsure_masks": [{"n": 2, "mask": "m1"}]})));
        assert!(has_problems(&unsure) && line_of("p003", Some(&unsure), None, 0).ends_with("1 unsure masks to look at"));
        let held = row_of(&job(JobState::Done), &ok(json!({"counts": "3 ok, 2 held", "queued": [], "waiting_lama": [{"n": 1}, {"n": 2}], "held": [{"n": 1, "mask": "m1"}, {"n": 2, "mask": "m2"}]})));
        assert_eq!(line_of("p003", Some(&held), None, 0), "p003 done: 3 ok, 2 held, 2 masks held for your look: `vchmasks`");
        let tone = row_of(&job(JobState::Done), &json!({"results": [{"ok": true, "result": {"counts": "1 ok"}, "damage": [{"kind": "tone", "box": [58, 1686, 375, 1990], "px": 12737, "near": 16}]}]}));
        assert!(has_problems(&tone) && line_of("p010", Some(&tone), None, 0).ends_with("DAMAGE: its clean took 12737 px of a pattern flat in 1 place (`damage`): take it back"), "{}", line_of("p010", Some(&tone), None, 0));
        let mut failed = job(JobState::Failed);
        failed.error = Some("no such page".into());
        let f = row_of(&failed, &json!({"results": []}));
        assert_eq!(line_of("p004", Some(&f), None, 0), "p004 failed: no such page");
        let refused = json!({"state": "done", "verdict": "no", "refused": ["ai_remove: not queued: m3 makes holes 52 px deep"]});
        assert_eq!(line_of("p003", Some(&refused), None, 0), "p003 done no, REFUSED: ai_remove: not queued: m3 makes holes 52 px deep");
        let said = row_of(&job(JobState::Done), &json!({"results": [{"ok": false, "said": "no guion for this page"}]}));
        assert_eq!(line_of("p005", Some(&said), None, 0), "p005 failed: no guion for this page", "a tool's own refusal is the page's failure");
        let all = problems_of(&[("p001".into(), good), ("p002".into(), bad), ("p004".into(), f)]);
        assert!(all.get("p001").is_none(), "nothing for what came out bueno");
        assert_eq!(all["p002"]["left"][0]["problems"][0]["fix"], "edit_text");
        assert_eq!(all["p002"]["image_url"], "u");
        assert_eq!(all["p004"]["why"], "no such page");
        // (still on its way)
        let mut run = job(JobState::Running);
        run.started = 1000;
        assert_eq!(line_of("p006", None, Some(&run), 9000), "p006 running 8 s");
        assert_eq!(line_of("p007", None, Some(&job(JobState::Queued)), 0), "p007 queued");
    }

    #[test]
    fn clean_items_of_a_chapter_takes_all_and_queues() {
        assert_eq!(input_of("clean_items", &Value::Null, false), json!({"items": "all", "queue": true}));
        assert_eq!(input_of("clean_items", &json!({"items": [3]}), false), json!({"items": [3], "queue": true}));
        assert_eq!(input_of("type_auto", &json!({"retype": true}), false), json!({"retype": true}));
        assert_eq!(input_of("page_auto", &json!("x"), false), json!({}));
        // (Máxima calidad: the masks held for a look, never on type_auto, which makes none)
        assert_eq!(input_of("page_auto", &Value::Null, true), json!({"hold": true}));
        assert_eq!(input_of("clean_items", &Value::Null, true), json!({"items": "all", "queue": true, "hold": true}));
        assert_eq!(input_of("type_auto", &Value::Null, true), json!({}));
        assert!(is_calidad("calidad") && !is_calidad("rapido") && !is_calidad(""));
    }

    #[test]
    fn where_the_time_went_in_a_line() {
        let r = |secs: u64, l: f64| json!({"secs": secs, "times": {"letter": l, "review": 1.0}});
        let t = took_of(&[("a".into(), r(10, 2.4)), ("b".into(), r(30, 3.3))]);
        assert_eq!(t, json!({"job_secs_sum": 40, "job_secs_most": 30, "steps": {"letter": 6, "review": 2}}));
    }

    fn recipe_of(modo: &str, parte: &str) -> String {
        let q = Q { p: "o".into(), ch: "c1".into(), ..Default::default() };
        recipe("https://x/agent/v1", &q, "es", false, modo, parte, &names(&["p001", "p002", "p003"]))
    }

    #[test]
    fn each_part_says_only_its_own() {
        let guion = recipe_of("", "guion");
        assert!(guion.contains("vchput") && guion.contains("## Translating") && guion.contains("P-PERO") && guion.contains("vchdone"), "{guion}");
        for no in ["## Fixes", "edit_text", "clean_items", "letter_items", "page_auto", "ai_mask"] {
            assert!(!guion.contains(no), "a translator's guide says {no}");
        }
        let tipeo = recipe_of("rapido", "tipeo");
        assert!(tipeo.contains("vchrun type_auto") && tipeo.contains("## Fixes") && tipeo.contains("## Translating") && tipeo.contains("stay under your text"));
        for no in ["vchrun page_auto", "ai_mask", "ai_remove", "clean_items", "vchlama", "## Fast"] {
            assert!(!tipeo.contains(no), "only the type says {no}");
        }
        let limpia = recipe_of("", "limpieza");
        assert!(limpia.contains("vchrun clean_items") && limpia.contains("vchlama") && limpia.contains("## Fixes"));
        for no in ["## Translating", "vchput", "## The guion"] {
            assert!(!limpia.contains(no), "only the clean says {no}");
        }
        let todo = recipe_of("calidad", "");
        assert!(todo.contains("## Asking your person") && !tipeo.contains("## Asking your person"), "the whole work says when to ask");
        assert!(todo.contains("vchrun page_auto") && todo.contains("vchlama") && todo.contains("vchlook") && todo.contains("## Translating") && !["{BASE}", "{CQ}", "{START}", "{LOOK}", "{LANG}", "{P}", "{CH}"].iter().any(|k| todo.contains(k)), "{}", &todo[..300]);
        assert!(recipe_of("rapido", "").contains("look at those sheets only") && recipe_of("rapido", "").contains("the whole chapter small") && !recipe_of("rapido", "").contains("vchlook all"));
        assert!(todo.contains("3 pages (p001 to p003)") && todo.contains("v.sh?p=o&ch=c1&modo=calidad'") && recipe_of("rapido", "").contains("v.sh?p=o&ch=c1'"));
    }

    #[test]
    fn in_maxima_calidad_the_masks_are_looked_at_and_decided_before_manga_lama() {
        for (modo, parte) in [("calidad", ""), ("calidad", "limpieza"), ("", "")] {
            let g = recipe_of(modo, parte);
            let (look, lama) = (g.find("`vchmasks`").unwrap_or_else(|| panic!("{modo} {parte}: no vchmasks")), g.find("`vchlama`").unwrap());
            assert!(look < lama, "{modo} {parte}: the masks after Manga LaMa");
            assert!(g.contains("## Masks before Manga LaMa") && g.contains("vchmasks decide.json") && g.contains("Without looking") && g.contains("\"rest\":\"ok\""), "{modo} {parte}");
            // (the usual mistakes, each with its call)
            for call in ["{\"add\":[ids]}", "{\"from\":\"letters\"}", "{\"out\":[ids]}", "{\"grow\":6}", "\"no\""] {
                assert!(g.contains(call), "{modo} {parte}: no {call}");
            }
            assert!(g.contains("vchdone") && g.contains("15 min"), "who queues what nobody decided");
        }
        for (modo, parte) in [("rapido", ""), ("calidad", "tipeo"), ("calidad", "guion"), ("rapido", "limpieza")] {
            assert!(!recipe_of(modo, parte).contains("vchmasks"), "{modo} {parte} holds no mask");
        }
        // (a page's own Maximum quality: page_auto holds them, vmasks shows and decides)
        let q = Q { p: "o".into(), ch: "c1".into(), pg: "p001".into(), ..Default::default() };
        let page = page_guide("https://x/agent/v1", &q, "es", false, "calidad", "", None);
        assert!(page.contains("page_auto holds them") && page.contains("&modo=calidad'") && page.contains("`vmasks`") && page.contains("vmasks decide.json") && page.contains("Without looking"));
        assert!(!page_guide("https://x/agent/v1", &q, "es", false, "rapido", "", None).contains("vmasks"));
        assert_eq!(HELD_WAIT_S, 15 * 60, "the guide says 15 min; maskcheck.HELD_WAIT too");
    }

    #[test]
    fn the_recipe_is_said_once_and_small_beside_twenty_page_guides() {
        let q = Q { p: "o".into(), ch: "c1".into(), pg: "p001".into(), ..Default::default() };
        let page = page_guide("https://x/agent/v1", &q, "es", false, "rapido", "tipeo", Some((1000, 1400)));
        assert!(recipe_of("rapido", "tipeo").len() < page.len() + 2000, "{} {}", recipe_of("rapido", "tipeo").len(), page.len());
        assert!(recipe_of("", "guion").len() < 15_000, "{}", recipe_of("", "guion").len());
    }

    #[test]
    fn a_pages_fixes_say_the_last_verdict_and_what_was_refused() {
        let v = json!({"results": [
            {"name": "edit_text", "ok": false, "said": "NOT TAKEN for item 7"},
            {"name": "center_in_balloon", "ok": true, "said": "moved"},
            {"name": "review", "ok": true, "result": {"verdict": "no", "left": [{"n": 2, "problems": [{"kind": "size"}]}], "rounds_left": 2}},
        ], "version": 3});
        let row = row_of(&job(JobState::Done), &v);
        assert_eq!(row["state"], "done");
        assert_eq!(row["verdict"], "no");
        assert_eq!(row["rounds_left"], 2);
        assert!(row["refused"][0].as_str().unwrap().contains("edit_text: NOT TAKEN"));
        assert!(has_problems(&row));
        let out = problems_of(&[("p005".to_string(), row)]);
        assert!(out["p005"]["refused"].is_array());
    }

    #[test]
    fn every_helper_a_recipe_names_exists() {
        for parte in ["", "tipeo", "limpieza", "guion"] {
            let g = recipe_of("calidad", parte);
            for w in g.split(|c: char| !c.is_alphanumeric()).filter(|w| w.starts_with("vch")) {
                assert!(V_SH.contains(&format!("{w}() {{")), "{parte}: {w}");
            }
        }
    }
}
