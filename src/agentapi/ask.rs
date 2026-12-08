//! `preguntar`: an agent asks the person who started it, with 2 to 4 options, before something only they can decide
//! (spending beyond what they asked for, overwriting their own work, two ways that give different results). The
//! question shows where the agent's activity shows in the app, and anyone of the scan who may open the page answers it
//! with one click (`api/agent-ask`). The agent goes on with other pages meanwhile and reads the answer when it needs it
//! (`GET preguntar?id=&wait=`); with no answer in `WAIT_MS` it takes the option it marked cautious (don't spend, don't
//! overwrite) and says so. Questions are kept on disk (`agent-asks.json` in the state folder, written at each change):
//! a restart (a deploy) used to forget them while their agents and people waited.

use super::{emit, Agent, Q, R, S};
use crate::api::{err, Access, Who};
use crate::store::now_ms;
use axum::extract::Query;
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Mutex, OnceLock};

/// How long a question waits for its person before the cautious option is taken.
pub const WAIT_MS: u64 = 10 * 60_000;
/// Answered or timed-out questions are forgotten after this long.
const KEPT_MS: u64 = 6 * 3_600_000;
/// (a glossary review's changes in short fit)
const QUESTION_MAX: usize = 600;
const OPTION_MAX: usize = 80;
/// The squares one question may list (Relleno generativo), and up to how many get an option of their own.
pub const SQUARES_MAX: usize = 8;
const SQUARES_EACH: usize = 4;

#[derive(Debug, Clone, PartialEq, serde::Serialize, Deserialize)]
pub struct Ask {
    pub id: u64,
    /// The agent's session on the app's screens (`<token>|<page>`) and its token's id.
    pub session: String,
    pub agent: String,
    pub name: String,
    /// Where it shows: the page (`project/chapter/page`) or the work.
    pub key: String,
    pub question: String,
    pub options: Vec<String>,
    /// The option taken when nobody answers: the one that spends nothing and overwrites nothing.
    pub cautious: usize,
    pub at: u64,
    /// The option chosen, who chose it and when.
    pub answer: Option<(usize, String, u64)>,
    /// A yes already spent on what it allowed (Relleno generativo: one square per yes).
    pub used: bool,
    /// The Traducir con IA review run it's about: the app offers Revisar glosario on it.
    pub review: Option<u64>,
    /// Relleno generativo's squares it asks about (raw px), and which of them a yes already used: the answer
    /// allows those its option names, each once.
    pub squares: Vec<[f64; 4]>,
    pub spent: Vec<bool>,
}

/// The options of a question about `n` squares: one for each (up to `SQUARES_EACH`) besides all of them, and none,
/// the cautious one, last.
pub fn square_options(n: usize) -> Vec<String> {
    if n == 1 {
        return vec!["Sí, rellenar ese cuadrado".into(), "No".into()];
    }
    let mut o = vec![format!("Los {n} cuadrados")];
    if n <= SQUARES_EACH {
        o.extend((1..=n).map(|i| format!("Solo el {i}")));
    }
    o.push("Ninguno".into());
    o
}

/// What one square of Relleno generativo is charged, about: by its side (the resolution the model paints at), as
/// `credits::price` charges it.
fn square_charge(sq: &[f64; 4]) -> f64 {
    let side = (sq[2] - sq[0]).max(sq[3] - sq[1]).max(1.0).ceil() as u32;
    let usd = crate::genfill::resolution_for(side).map_or(crate::genfill::RESOLUTIONS[crate::genfill::RESOLUTIONS.len() - 1].2, |r| r.2);
    crate::credits::price(usd)
}

/// A question's options with the price of each paid one: a square question's by its squares (all, each, none free);
/// another's that names Relleno generativo with no price, at a typical square's.
pub fn priced(options: &[String], squares: &[[f64; 4]]) -> Vec<String> {
    let said = |usd: f64| format!("unos US${:.2}", usd.max(0.01));
    if !squares.is_empty() {
        let n = squares.len();
        return options
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let allowed = squares_allowed(n, i);
                if allowed.is_empty() {
                    return o.clone();
                }
                format!("{o}, {}", said(allowed.iter().map(|k| square_charge(&squares[*k])).sum()))
            })
            .collect();
    }
    let typical = crate::credits::price(crate::genfill::RESOLUTIONS[1].2);
    options.iter().map(|o| if o.to_lowercase().contains("relleno generativo") && !o.contains("US$") { format!("{o}, {}", said(typical)) } else { o.clone() }).collect()
}

/// The squares (0-based) option `choice` of a question about `n` squares allows.
pub fn squares_allowed(n: usize, choice: usize) -> Vec<usize> {
    let opts = square_options(n).len();
    match choice {
        _ if choice + 1 >= opts => vec![],
        0 => (0..n).collect(),
        i => vec![i - 1],
    }
}

/// Whether an agent's `bx` is that square: its middle inside it and most of either over the other.
fn same_square(a: &[f64; 4], bx: &[f64]) -> bool {
    let [x0, y0, x1, y1] = *a;
    let (b0, c0, b1, c1) = (bx[0], bx[1], bx[2], bx[3]);
    let (mx, my) = ((b0 + b1) / 2.0, (c0 + c1) / 2.0);
    let inter = ((x1.min(b1) - x0.max(b0)).max(0.0)) * ((y1.min(c1) - y0.max(c0)).max(0.0));
    let small = ((x1 - x0) * (y1 - y0)).min((b1 - b0) * (c1 - c0)).max(1.0);
    (x0..=x1).contains(&mx) && (y0..=y1).contains(&my) && inter >= 0.5 * small
}

impl Ask {
    /// Where it stands at `now`: answered, waiting or timed out (then the cautious option holds).
    pub fn said(&self, now: u64) -> Value {
        let base = json!({"id": self.id, "question": self.question, "options": self.options, "cautious": self.cautious, "until": self.at + WAIT_MS});
        let mut v = base;
        match &self.answer {
            Some((i, by, at)) => {
                v["state"] = json!("answered");
                v["choice"] = json!(i);
                v["option"] = json!(self.options[*i]);
                v["by"] = json!(by);
                v["answered_at"] = json!(at);
                v["said"] = json!(format!("{by} chose «{}»: do that", self.options[*i]));
                if !self.squares.is_empty() {
                    let ok: Vec<usize> = squares_allowed(self.squares.len(), *i).into_iter().filter(|k| !self.spent.get(*k).copied().unwrap_or(false)).collect();
                    v["allowed"] = json!(ok.iter().map(|k| json!({"square": k + 1, "box": self.squares[*k]})).collect::<Vec<_>>());
                    v["said"] = json!(if ok.is_empty() {
                        format!("{by} chose «{}»: no square to fill", self.options[*i])
                    } else {
                        format!("{by} chose «{}»: fill exactly those squares (`allowed`), each once, with genfill {{\"box\": its box, \"ask\": {}}}", self.options[*i], self.id)
                    });
                }
            }
            None if now >= self.at + WAIT_MS => {
                v["state"] = json!("timed_out");
                v["choice"] = json!(self.cautious);
                v["option"] = json!(self.options[self.cautious]);
                v["said"] = json!(format!("nobody answered in 10 minutes: take the cautious option «{}» and say so in your reply", self.options[self.cautious]));
            }
            None => {
                v["state"] = json!("waiting");
                v["said"] = json!("nobody answered yet: go on with what doesn't depend on it, and read it again later (GET preguntar?id=…&wait=85)");
            }
        }
        v
    }

    /// For the app: the question and its options, open or not.
    pub fn shown(&self, now: u64) -> Value {
        let mut v = self.said(now);
        v["session"] = json!(self.session);
        v["name"] = json!(self.name);
        v["key"] = json!(self.key);
        v["at"] = json!(self.at);
        if let Some(r) = self.review {
            v["review"] = json!(r);
        }
        if !self.squares.is_empty() {
            v["squares"] = json!(self.squares);
        }
        v
    }
}

/// Where the questions are kept (set once at start by the server; tests keep them in memory only).
static KEPT: OnceLock<std::path::PathBuf> = OnceLock::new();

/// The questions kept in `state_dir` read back (those not older than `KEPT_MS`), and kept there from now on.
pub fn keep_in(state_dir: &std::path::Path) {
    let path = state_dir.join("agent-asks.json");
    let now = crate::store::now_ms();
    let read: Vec<Ask> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    for a in read.into_iter().filter(|a| now.saturating_sub(a.at) < KEPT_MS) {
        if !l.iter().any(|x| x.id == a.id) {
            l.push(a);
        }
    }
    let _ = KEPT.set(path);
}

/// The list written where it's kept, when it is (called with the lock held: one writer at a time).
fn save(l: &[Ask]) {
    if let Some(p) = KEPT.get() {
        if let Err(e) = serde_json::to_vec(l).map_err(anyhow::Error::from).and_then(|b| crate::store::write_atomic(p, &b)) {
            tracing::warn!("agent questions not kept: {e:#}");
        }
    }
}

fn asks() -> &'static Mutex<Vec<Ask>> {
    static A: OnceLock<Mutex<Vec<Ask>>> = OnceLock::new();
    A.get_or_init(Default::default)
}

/// A new question, checked. -> it, or why not (in English, for the agent).
#[allow(clippy::too_many_arguments)]
pub fn put(session: &str, agent: &str, name: &str, key: &str, question: &str, options: &[String], cautious: Option<usize>, now: u64) -> Result<Ask, String> {
    let question = question.trim();
    if question.is_empty() || question.chars().count() > QUESTION_MAX {
        return Err(format!("`question`: one short question in Spanish, at most {QUESTION_MAX} letters"));
    }
    let options: Vec<String> = options.iter().map(|o| o.trim().to_string()).collect();
    // (2 to 4 an agent's; a question about squares up to all, each of 4 and none)
    if !(2..=SQUARES_EACH + 2).contains(&options.len()) || options.iter().any(|o| o.is_empty() || o.chars().count() > OPTION_MAX) {
        return Err(format!("`options`: 2 to 4 short answers in Spanish, at most {OPTION_MAX} letters each"));
    }
    let Some(cautious) = cautious.filter(|c| *c < options.len()) else {
        return Err("`cautious`: the number (from 0) of the option that spends nothing and overwrites nothing, taken if nobody answers in 10 minutes".into());
    };
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    l.retain(|a| now.saturating_sub(a.at) < KEPT_MS);
    let id = l.iter().map(|a| a.id).max().unwrap_or(now).max(now) + 1;
    let a = Ask { id, session: session.into(), agent: agent.into(), name: name.into(), key: key.into(), question: question.into(), options, cautious, at: now, answer: None, used: false, review: None, squares: vec![], spent: vec![] };
    l.push(a.clone());
    save(&l);
    Ok(a)
}

/// The person's click. -> the question answered, or why not (Spanish, for the app).
pub fn answer(id: u64, choice: usize, by: &str, may: impl Fn(&str) -> bool, now: u64) -> Result<Ask, String> {
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    let a = l.iter_mut().find(|a| a.id == id && may(&a.key)).ok_or("Esa pregunta ya no está.")?;
    if a.answer.is_some() {
        return Err("Alguien ya la respondió.".into());
    }
    if now >= a.at + WAIT_MS {
        return Err("Pasaron 10 minutos: el agente ya siguió con la opción prudente.".into());
    }
    if choice >= a.options.len() {
        return Err("Esa opción no existe.".into());
    }
    a.answer = Some((choice, by.to_string(), now));
    let done = a.clone();
    save(&l);
    Ok(done)
}

/// A person's yes for one step on one page (approving it, the Reglas): question `id` of this agent about page `key`,
/// answered by a person with an option that isn't the cautious one, and not used before; used now. A Relleno
/// generativo square (`square`, raw px) takes a question that listed it, answered with an option that allows it, each
/// square once. No answer, a timed out one or the cautious option is a no. -> why not (English, for the agent).
pub fn take_yes(id: u64, agent: &str, key: &str, square: Option<&[f64]>) -> Result<(), String> {
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    let a = l.iter_mut().find(|a| a.id == id && a.agent == agent).ok_or("no such question of yours (questions older than 6 hours are forgotten): ask again with preguntar")?;
    if a.key != key {
        return Err(format!("question {id} is about {}, not this page: ask about this page", a.key));
    }
    if let Some(bx) = square {
        if a.squares.is_empty() {
            return Err(format!("question {id} listed no squares: ask with preguntar and `squares` [[x0,y0,x1,y1], …] (every square you'd fill, in one question)"));
        }
        let Some((i, _, _)) = a.answer else {
            return Err(format!("question {id} has no answer yet (no answer means no): wait for it with GET preguntar?id={id}&wait=85, and go on with what doesn't need it"));
        };
        let allowed = squares_allowed(a.squares.len(), i);
        if allowed.is_empty() {
            return Err(format!("your person chose «{}» in question {id}: that's a no, don't fill", a.options[i]));
        }
        let Some(k) = (0..a.squares.len()).find(|k| bx.len() == 4 && same_square(&a.squares[*k], bx)) else {
            return Err(format!("that box is none of the squares question {id} listed: fill only those, with their boxes"));
        };
        if !allowed.contains(&k) {
            return Err(format!("your person didn't allow square {} in question {id} (they chose «{}»)", k + 1, a.options[i]));
        }
        if a.spent.get(k).copied().unwrap_or(false) {
            return Err(format!("square {} of question {id} was already filled: each square once", k + 1));
        }
        a.spent.resize(a.squares.len(), false);
        a.spent[k] = true;
        save(&l);
        return Ok(());
    }
    if a.used {
        return Err(format!("the yes of question {id} was already used: one yes is one square. Ask again for another"));
    }
    match a.answer {
        None => Err(format!("question {id} has no answer yet (no answer means no): wait for it with GET preguntar?id={id}&wait=85, and go on with what doesn't need it")),
        Some((i, _, _)) if i == a.cautious => Err(format!("your person chose «{}» in question {id}: that's a no, don't fill", a.options[i])),
        Some(_) => {
            a.used = true;
            save(&l);
            Ok(())
        }
    }
}

/// A yes taken for a step that was then refused (the Reglas' checks, a conflict): usable again.
pub fn give_back(id: u64) {
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = l.iter_mut().find(|a| a.id == id && a.squares.is_empty()) {
        a.used = false;
        save(&l);
    }
}

pub fn get(id: u64) -> Option<Ask> {
    asks().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|a| a.id == id).cloned()
}

/// The questions shown on a page or work (`key`), the open ones and those answered in the last hour.
pub fn on(key: &str, now: u64) -> Vec<Ask> {
    let work = key.split('/').next().unwrap_or("");
    asks().lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|a| (a.key == key || a.key.split('/').next() == Some(work)) && now.saturating_sub(a.at) < 3_600_000 + WAIT_MS).cloned().collect()
}

/// The questions still waiting for their person at `now`.
pub fn open(now: u64) -> Vec<Ask> {
    asks().lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|a| a.answer.is_none() && now < a.at + WAIT_MS).cloned().collect()
}

/// Every question of a token (its run ended: none of them waits any more).
pub fn drop_of(agent: &str) {
    let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
    l.retain(|a| a.agent != agent);
    save(&l);
}

#[derive(Deserialize)]
pub(crate) struct AskBody {
    #[serde(default)]
    question: String,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    cautious: Option<usize>,
    /// The Traducir con IA review run the question is about.
    #[serde(default)]
    review: Option<u64>,
    /// Relleno generativo's squares it asks about, raw px: the server makes the options (all, each, none).
    #[serde(default)]
    squares: Vec<Vec<f64>>,
}

/// `POST preguntar` `{question, options, cautious}`: the question shown to the person, at once. -> `{id, until, said}`.
pub(crate) async fn post(axum::extract::State(app): S, Agent(t): Agent, Query(q): Query<Q>, Json(b): Json<AskBody>) -> R {
    let named = !q.p.is_empty() && !q.ch.is_empty() && !q.pg.is_empty();
    let key = if named { format!("{}/{}/{}", q.p, q.ch, q.pg) } else { q.p.clone() };
    if key.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "p (the work) is needed, and ch and pg when it's about a page"));
    }
    let session = if named { format!("{}|{key}", t.id) } else { t.id.clone() };
    let now = now_ms();
    let squares = squares_of(&b.squares, named).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    if squares.is_empty() && b.options.len() > 4 {
        return Err(err(StatusCode::BAD_REQUEST, format!("`options`: 2 to 4 short answers in Spanish, at most {OPTION_MAX} letters each")));
    }
    let (options, cautious) = if squares.is_empty() { (b.options.clone(), b.cautious) } else { (square_options(squares.len()), Some(square_options(squares.len()).len() - 1)) };
    let mut a = put(&session, &t.id, &t.name, &key, &b.question, &options, cautious, now).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    // (a paid option says its price: what the person chooses, they choose knowing it)
    a.options = priced(&a.options, &squares);
    a.review = b.review;
    a.spent = vec![false; squares.len()];
    a.squares = squares;
    {
        let mut l = asks().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(x) = l.iter_mut().find(|x| x.id == a.id) {
            x.review = a.review;
            x.options = a.options.clone();
            x.squares = a.squares.clone();
            x.spent = a.spent.clone();
        }
        save(&l);
    }
    emit(&app, &key, json!({"token": session, "name": t.name, "kind": "ask", "ask": a.shown(now), "at": now}));
    crate::capibot::asked(&app, &t, &a);
    let mut v = a.said(now);
    v["said"] = json!("asked: your person sees it in the app with its options. Go on with what doesn't depend on it; read the answer with GET preguntar?id=…&wait=85 when you need it. With no answer in 10 minutes the cautious option holds");
    Ok(Json(v))
}

/// A question's squares, checked: on a page, 1 to `SQUARES_MAX`, each `[x0, y0, x1, y1]` with x1 > x0, y1 > y0.
fn squares_of(said: &[Vec<f64>], on_page: bool) -> Result<Vec<[f64; 4]>, String> {
    if said.is_empty() {
        return Ok(vec![]);
    }
    if !on_page || said.len() > SQUARES_MAX {
        return Err(format!("`squares`: 1 to {SQUARES_MAX} boxes [x0,y0,x1,y1] in raw px, on one page (ch and pg)"));
    }
    said.iter()
        .map(|b| match b.as_slice() {
            [x0, y0, x1, y1] if x1 > x0 && y1 > y0 => Ok([*x0, *y0, *x1, *y1]),
            _ => Err("`squares`: each [x0,y0,x1,y1] in raw px, x1 > x0 and y1 > y0".to_string()),
        })
        .collect()
}

#[derive(Deserialize)]
pub(crate) struct WaitQ {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    wait: u64,
}

/// `GET preguntar?id=&wait=`: the answer, waiting for it up to `wait` s (85 at most).
pub(crate) async fn wait(Agent(t): Agent, Query(q): Query<WaitQ>) -> R {
    let t0 = std::time::Instant::now();
    loop {
        let a = get(q.id).filter(|a| a.agent == t.id).ok_or_else(|| err(StatusCode::NOT_FOUND, "no such question of yours (questions are forgotten when the server restarts: ask again if it still matters)"))?;
        let v = a.said(now_ms());
        if v["state"] != "waiting" || t0.elapsed().as_secs() >= q.wait.min(85) {
            return Ok(Json(v));
        }
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    }
}

#[derive(Deserialize)]
pub struct AnswerBody {
    id: u64,
    choice: usize,
}

/// `POST /api/agent-ask` `{id, choice}`: one click of anyone who may open the page.
pub async fn app_answer(axum::extract::State(app): S, who: Who, access: Access, Json(b): Json<AnswerBody>) -> R {
    let now = now_ms();
    let a = answer(b.id, b.choice, &who.0, |key| access.ok_key(key), now).map_err(|e| err(StatusCode::CONFLICT, e))?;
    emit(&app, &a.key, json!({"token": a.session, "name": a.name, "kind": "answered", "ask": a.shown(now), "at": now}));
    crate::capibot::answered(&app, &a, &crate::api::person_name(&app, &who.0));
    Ok(Json(a.shown(now)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(l: &[&str]) -> Vec<String> {
        l.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_question_is_shown_answered_once_and_times_out_to_the_cautious_option() {
        let o = opts(&["Sí, con Relleno generativo", "No, limpiar a mano"]);
        assert!(put("s", "tq1", "Capibot", "w/c1/p1", "", &o, Some(1), 1000).is_err(), "a question is needed");
        assert!(put("s", "tq1", "Capibot", "w/c1/p1", "¿Uso Relleno generativo?", &opts(&["Sí"]), Some(0), 1000).is_err(), "2 to 4 options");
        assert!(put("s", "tq1", "Capibot", "w/c1/p1", "¿Uso Relleno generativo?", &o, None, 1000).is_err(), "the cautious one said");
        assert!(put("s", "tq1", "Capibot", "w/c1/p1", "¿Uso Relleno generativo?", &o, Some(2), 1000).is_err(), "one of them");
        let a = put("tq1|w/c1/p1", "tq1", "Capibot", "w/c1/p1", "¿Uso Relleno generativo en el cartel?", &o, Some(1), 1000).unwrap();
        // shown: on its page and on another page of its work, never on another work
        assert!(on("w/c1/p1", 2000).iter().any(|x| x.id == a.id) && on("w/c1/p9", 2000).iter().any(|x| x.id == a.id));
        assert!(!on("x/c1/p1", 2000).iter().any(|x| x.id == a.id));
        assert_eq!(a.said(2000)["state"], "waiting");
        // only who may open its page answers it
        assert!(answer(a.id, 0, "ana", |_| false, 2000).is_err());
        assert!(answer(a.id, 5, "ana", |_| true, 2000).is_err(), "no such option");
        let got = answer(a.id, 0, "ana", |_| true, 3000).unwrap();
        let v = got.said(4000);
        assert_eq!((v["state"].as_str(), v["choice"].as_u64(), v["by"].as_str()), (Some("answered"), Some(0), Some("ana")));
        assert!(answer(a.id, 1, "beto", |_| true, 5000).is_err(), "answered once");
        // nobody answers: the cautious option after 10 minutes, and a late click is refused
        let b = put("tq1|w/c1/p2", "tq1", "Capibot", "w/c1/p2", "¿Traduzco con IA las páginas 5 a 9?", &opts(&["Sí", "No", "Solo la 5"]), Some(1), 10_000).unwrap();
        assert_eq!(b.said(10_000 + WAIT_MS - 1)["state"], "waiting");
        let late = b.said(10_000 + WAIT_MS);
        assert_eq!((late["state"].as_str(), late["choice"].as_u64(), late["option"].as_str()), (Some("timed_out"), Some(1), Some("No")));
        assert!(late["said"].as_str().unwrap().contains("cautious"));
        assert!(answer(b.id, 0, "ana", |_| true, 10_000 + WAIT_MS).is_err());
        // a yes for one step (approving a page): answered by the person, not the cautious option, this page, used once
        assert!(take_yes(a.id, "tq2", "w/c1/p1", None).is_err(), "another agent's question");
        assert!(take_yes(a.id, "tq1", "w/c1/p2", None).unwrap_err().contains("not this page"));
        assert!(take_yes(a.id, "tq1", "w/c1/p1", Some(&[0.0, 0.0, 10.0, 10.0])).unwrap_err().contains("listed no squares"), "a square needs a question that lists it");
        assert!(take_yes(a.id, "tq1", "w/c1/p1", None).is_ok());
        assert!(take_yes(a.id, "tq1", "w/c1/p1", None).unwrap_err().contains("already used"), "one yes, one use");
        give_back(a.id);
        assert!(take_yes(a.id, "tq1", "w/c1/p1", None).is_ok(), "a refused step gives its yes back");
        assert!(take_yes(a.id, "tq1", "w/c1/p1", None).unwrap_err().contains("already used"));
        assert!(take_yes(b.id, "tq1", "w/c1/p2", None).unwrap_err().contains("no answer"), "no answer is no");
        let c = put("tq1|w/c1/p3", "tq1", "Capibot", "w/c1/p3", "¿Aprobar la página?", &o, Some(1), 20_000).unwrap();
        answer(c.id, 1, "ana", |_| true, 21_000).unwrap();
        assert!(take_yes(c.id, "tq1", "w/c1/p3", None).unwrap_err().contains("a no"), "the cautious option is a no");
        // a run's end takes its questions away
        drop_of("tq1");
        assert!(get(a.id).is_none() && get(b.id).is_none());
    }

    fn with_squares(id_from: u64, key: &str, sq: &[[f64; 4]]) -> Ask {
        let n = sq.len();
        let a = put(&format!("tq3|{key}"), "tq3", "Capibot", key, "¿Relleno generativo en estos cuadrados?", &square_options(n), Some(square_options(n).len() - 1), id_from).unwrap();
        let mut l = asks().lock().unwrap();
        let x = l.iter_mut().find(|x| x.id == a.id).unwrap();
        x.squares = sq.to_vec();
        x.spent = vec![false; n];
        x.clone()
    }

    #[test]
    fn questions_survive_a_restart() {
        let d = std::env::temp_dir().join(format!("capikoma-asks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let now = crate::store::now_ms();
        let a = Ask { id: 4242, session: "s".into(), agent: "tok-restart".into(), name: "Claude".into(), key: "w/c/p".into(), question: "¿Sí?".into(), options: opts(&["Sí", "No"]), cautious: 1, at: now, answer: None, used: false, review: None, squares: vec![], spent: vec![] };
        std::fs::write(d.join("agent-asks.json"), serde_json::to_vec(&vec![a.clone()]).unwrap()).unwrap();
        keep_in(&d);
        assert_eq!(get(4242), Some(a), "read back at start");
    }

    #[test]
    fn a_paid_option_says_its_price() {
        // (two squares: 700 px paints at 768, US$0.008; 1000 px at 1K, US$0.009; charged at credits::price)
        let sq = [[0.0, 0.0, 700.0, 500.0], [0.0, 0.0, 1000.0, 900.0]];
        let (a, b) = (crate::credits::price(0.008), crate::credits::price(0.009));
        let got = priced(&square_options(2), &sq);
        assert_eq!(got[0], format!("Los 2 cuadrados, unos US${:.2}", a + b));
        assert_eq!(got[1], format!("Solo el 1, unos US${a:.2}"));
        assert_eq!(got[2], format!("Solo el 2, unos US${b:.2}"));
        assert_eq!(got[3], "Ninguno", "the cautious one is free");
        let one = priced(&square_options(1), &sq[..1]);
        assert_eq!(one, vec![format!("Sí, rellenar ese cuadrado, unos US${a:.2}"), "No".to_string()]);
        // (an option of its own words naming Relleno generativo, at a typical square's price; one with a price stays)
        let free = priced(&opts(&["Usar Relleno generativo", "Dejarlo así", "Relleno generativo (US$0.05)"]), &[]);
        assert_eq!(free, vec![format!("Usar Relleno generativo, unos US${b:.2}"), "Dejarlo así".into(), "Relleno generativo (US$0.05)".into()]);
    }

    #[test]
    fn one_question_lists_several_squares_and_its_answer_allows_exactly_those_each_once() {
        assert_eq!(square_options(1), ["Sí, rellenar ese cuadrado", "No"]);
        assert_eq!(square_options(3), ["Los 3 cuadrados", "Solo el 1", "Solo el 2", "Solo el 3", "Ninguno"]);
        assert_eq!(square_options(6), ["Los 6 cuadrados", "Ninguno"], "past 4, all or none");
        assert_eq!((squares_allowed(3, 0), squares_allowed(3, 2), squares_allowed(3, 4)), (vec![0, 1, 2], vec![1], vec![]));
        assert!(squares_of(&[vec![1.0, 2.0, 3.0]], true).is_err() && squares_of(&[vec![0.0, 0.0, 9.0, 9.0]], false).is_err());
        assert!(squares_of(&vec![vec![0.0, 0.0, 9.0, 9.0]; SQUARES_MAX + 1], true).is_err());
        let sq = [[0.0, 0.0, 100.0, 100.0], [300.0, 300.0, 400.0, 400.0], [600.0, 0.0, 700.0, 90.0]];
        // all of them: each once, any order, nothing else
        let a = with_squares(50_000, "w/c2/p1", &sq);
        assert!(take_yes(a.id, "tq3", "w/c2/p1", Some(&sq[0])).unwrap_err().contains("no answer"));
        answer(a.id, 0, "ana", |_| true, 51_000).unwrap();
        assert_eq!(get(a.id).unwrap().said(52_000)["allowed"].as_array().unwrap().len(), 3);
        assert!(take_yes(a.id, "tq3", "w/c2/p1", Some(&[305.0, 298.0, 402.0, 401.0])).is_ok(), "its box, give or take");
        assert!(take_yes(a.id, "tq3", "w/c2/p1", Some(&sq[1])).unwrap_err().contains("already filled"), "each square once");
        assert!(take_yes(a.id, "tq3", "w/c2/p1", Some(&[1000.0, 1000.0, 1100.0, 1100.0])).unwrap_err().contains("none of the squares"));
        assert!(take_yes(a.id, "tq3", "w/c2/p1", Some(&sq[2])).is_ok() && take_yes(a.id, "tq3", "w/c2/p1", Some(&sq[0])).is_ok());
        assert_eq!(get(a.id).unwrap().said(53_000)["allowed"].as_array().unwrap().len(), 0, "all used");
        // only the 2nd: that one, the others refused; none: a no
        let b = with_squares(60_000, "w/c2/p2", &sq);
        answer(b.id, 2, "ana", |_| true, 61_000).unwrap();
        assert!(take_yes(b.id, "tq3", "w/c2/p2", Some(&sq[0])).unwrap_err().contains("didn't allow square 1"));
        assert!(take_yes(b.id, "tq3", "w/c2/p2", Some(&sq[1])).is_ok());
        let c = with_squares(70_000, "w/c2/p3", &sq);
        answer(c.id, 4, "ana", |_| true, 71_000).unwrap();
        assert!(take_yes(c.id, "tq3", "w/c2/p3", Some(&sq[0])).unwrap_err().contains("a no"));
        drop_of("tq3");
    }
}
