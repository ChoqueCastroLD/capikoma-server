//! Regenerar con IA: the whole page redrawn by an image model through OpenRouter's images route, in the app's cleaning
//! stage, at any time (the owner, 2026-11-19). The app renders the page (its clean view, or its base for the presets that
//! translate the lettering), brings it to the model's size keeping its proportions and sends that; this checks access and
//! the start rule on the work's scan, asks the model at the aspect ratio it takes closest to the page's, charges the real
//! cost to the scan's Capikoma balance by its spend line like every paid call (a failed try charged too, the provider
//! bills it, and half of it given back: genfill::refund_failed), and answers the model's picture as it came. The app
//! brings it to the page's own size and lays only what it changed over the page, so nothing else loses quality.
//! Prompts, pictures and keys are never logged.

use crate::api::{err, pay, Access, ApiError, Who};
use crate::credits::Payer;
use crate::genfill::{call_model_for, failed_said, key_of, read_reply, Refusal, Reply};
use crate::library::Page;
use crate::store::now_ms;
use crate::App;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::Json;
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

type S = State<Arc<App>>;
type R = Result<Json<Value>, ApiError>;

/// An image model the page can be redrawn with.
pub struct Model {
    pub id: &'static str,
    pub label: &'static str,
    /// What it's good at, said under its name.
    pub said: &'static str,
    /// Its `resolution` for a page (None: it takes none, its size follows the aspect ratio).
    pub resolution: Option<&'static str>,
    /// The longest side it paints at that resolution: the app sends the page at this size.
    pub side: u32,
    /// Its bigger resolution and side, for a big page (an upscaled one): what it paints there keeps more of its detail.
    pub big: Option<(&'static str, u32)>,
    /// The aspect ratios it takes ("w:h").
    pub ratios: &'static [&'static str],
    /// Its `quality`, for the models that take one.
    pub quality: Option<&'static str>,
    /// What one page costs us (US$), the estimate shown at twice that (credits::price); the real cost is charged.
    pub usd: f64,
    /// About how long it takes (seconds), shown as an estimate.
    pub secs: u32,
}

const FLUX_RATIOS: &[&str] = &["21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1", "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21"];
const GEMINI_RATIOS: &[&str] = &["1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9"];
const GROK_RATIOS: &[&str] = &["1:1", "3:4", "4:3", "9:16", "16:9", "2:3", "3:2", "9:19.5", "19.5:9", "9:20", "20:9", "1:2", "2:1", "21:9", "5:2"];
const OPENAI_RATIOS: &[&str] = &["1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "4:5", "5:4", "2:1", "1:2", "3:1", "1:3"];

/// The models, the first the default (the one Relleno generativo uses, cheap and fast). Costs from OpenRouter's prices
/// for a 2K page (its tokens per image), checked against the spend lines as they come.
pub const MODELS: &[Model] = &[
    Model {
        id: crate::genfill::MODEL,
        label: "FLUX 3 Klein",
        said: "El de Relleno generativo: rápido y barato, respeta el dibujo y la trama.",
        resolution: Some("2K"),
        side: 2048,
        big: Some(("4K", 4096)),
        ratios: FLUX_RATIOS,
        quality: None,
        usd: 0.02,
        secs: 20,
    },
    Model {
        id: "google/gemini-3.1-flash-image",
        label: "Nano Banana 2",
        said: "Google. Muy bueno siguiendo instrucciones y escribiendo texto.",
        resolution: Some("2K"),
        side: 2048,
        big: Some(("4K", 4096)),
        ratios: GEMINI_RATIOS,
        quality: None,
        usd: 0.11,
        secs: 30,
    },
    Model {
        id: "google/gemini-nano-banana-2.1",
        label: "Nano Banana 2.1",
        said: "Google, la versión más nueva: mejor edición y texto.",
        resolution: Some("2K"),
        side: 2048,
        big: Some(("4K", 4096)),
        ratios: GEMINI_RATIOS,
        quality: None,
        usd: 0.06,
        secs: 30,
    },
    Model {
        id: "x-ai/grok-imagine-image-2.0",
        label: "Grok Imagine Image 2.0",
        said: "xAI. Rápido; a veces cambia más de lo pedido.",
        resolution: Some("2K"),
        side: 2048,
        big: None,
        ratios: GROK_RATIOS,
        quality: Some("medium"),
        usd: 0.05,
        secs: 25,
    },
    Model {
        id: "openai/gpt-image-2.5-sunburst",
        label: "GPT Image 2.5 Sunburst",
        said: "OpenAI, el más preciso: el mejor para traducir textos estilizados. El más caro y lento.",
        resolution: None,
        side: 1536,
        big: None,
        ratios: OPENAI_RATIOS,
        quality: Some("high"),
        usd: 0.2,
        secs: 90,
    },
    Model {
        id: "openai/gpt-image-2.5-flare",
        label: "GPT Image 2.5 Flare",
        said: "OpenAI, la versión rápida: buen texto a menor costo.",
        resolution: None,
        side: 1536,
        big: None,
        ratios: OPENAI_RATIOS,
        quality: Some("medium"),
        usd: 0.07,
        secs: 40,
    },
];

pub fn model(id: &str) -> Option<&'static Model> {
    MODELS.iter().find(|m| m.id == id)
}

/// A preset: what the person picks, the instruction the model gets (editable), and which view it starts from.
pub struct Preset {
    pub id: &'static str,
    pub label: &'static str,
    pub prompt: &'static str,
    /// "clean": the clean view as it is now; "base": the page with its original lettering (to translate it).
    pub from: &'static str,
}

const KEEP: &str = "Keep everything else exactly as it is: the same drawing, line weight, screentones, shading, framing and panel borders, the same size and proportions. Do not crop, zoom, move or restyle anything.";

pub const PRESETS: &[Preset] = &[
    Preset {
        id: "textos-sfx",
        label: "Limpiar textos y SFX",
        prompt: "Remove all the text from this comic page: the words in the speech balloons and captions and the sound effects drawn over the art. Redraw what is behind each removed letter so it continues the drawing and screentone naturally, and leave the balloons empty and clean.",
        from: "clean",
    },
    Preset {
        id: "textos",
        label: "Limpiar textos",
        prompt: "Remove the text inside the speech balloons and captions of this comic page, leaving the balloons and boxes empty and clean. Do not touch the sound effects drawn over the art.",
        from: "clean",
    },
    Preset {
        id: "traducir-sfx",
        label: "Traducir SFX",
        prompt: "Translate the sound effects drawn over the art of this comic page into Spanish onomatopoeia (for example BLAM → ¡PLAM!, THOK → ¡TOC!, HA HA → ¡JA JA!), redrawing them in the same hand-drawn style, size, angle, weight and position as the originals. Leave the speech balloons as they are.",
        from: "base",
    },
    Preset {
        id: "traducir-estilizados",
        label: "Traducir textos estilizados",
        prompt: "Translate the stylized lettering of this comic page (titles, signs, logos and decorated words) into Spanish, redrawing each one in the same lettering style, size, angle and position as the original.",
        from: "base",
    },
];

/// The model's prompt: the person's (or the preset's) and the request to keep the rest, and the page's colours.
pub fn prompt_for(text: &str, gray: bool) -> String {
    let t: String = text.trim().chars().take(PROMPT_MAX).collect();
    let bw = if gray { " This is a black and white manga page: crisp black ink and screentone on white paper, no grey wash, no colour." } else { "" };
    format!("{t} {KEEP}{bw}")
}

const PROMPT_MAX: usize = 1200;
/// How long a whole page may take (the slowest model, a minute and a half on a good day).
const TIMEOUT_SECS: u64 = 300;
/// The biggest picture the app may send (the longest side any model paints, and some room).
const SEND_MAX: u32 = 4352;
/// What a page at the bigger resolution costs against the usual one (4K against 2K).
const BIG_COST: f64 = 2.0;
/// From this longest side on, a page is sent at the model's bigger resolution when it has one.
pub const BIG_FROM: u32 = 3000;

/// The ratio of `ratios` closest to `w` x `h` (by the log of their quotients: 2:3 and 3:2 are as far from 1:1).
pub fn closest_ratio(ratios: &[&'static str], w: u32, h: u32) -> &'static str {
    let want = (f64::from(w.max(1)) / f64::from(h.max(1))).ln();
    let of = |r: &str| {
        let (a, b) = r.split_once(':').unwrap_or(("1", "1"));
        (a.parse::<f64>().unwrap_or(1.0) / b.parse::<f64>().unwrap_or(1.0)).ln()
    };
    ratios.iter().copied().min_by(|a, b| (of(a) - want).abs().total_cmp(&(of(b) - want).abs())).unwrap_or("1:1")
}

pub fn request_body(m: &Model, prompt: &str, png: &[u8], ratio: &str, big: bool) -> Value {
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png));
    let mut b = json!({"model": m.id, "prompt": prompt, "aspect_ratio": ratio, "input_references": [{"type": "image_url", "image_url": {"url": url}}]});
    if let Some(r) = if big { m.big.map(|b| b.0) } else { None }.or(m.resolution) {
        b["resolution"] = json!(r);
    }
    if let Some(q) = m.quality {
        b["quality"] = json!(q);
    }
    b
}

#[derive(Deserialize)]
pub(crate) struct Q {
    p: String,
    #[serde(default)]
    ch: String,
    #[serde(default)]
    pg: String,
}

#[derive(Deserialize)]
pub(crate) struct Body {
    /// The page at the model's size, PNG, base64.
    png: String,
    model: String,
    #[serde(default)]
    prompt: String,
    /// The preset picked (its words may have been edited): a cleaning one answers where the page's texts are.
    #[serde(default)]
    preset: String,
}

/// The page's texts as read (its detect file), each box as shares of the raw's width and height: where a cleaning
/// preset may change the page (the model redrew the whole of Demo 006 greyer and left its letters: all of it went on
/// the page). None: the page wasn't read, or has no texts.
pub fn text_zones(page: &Page) -> Option<Vec<[f64; 4]>> {
    let (w, h) = page.raw_size()?;
    let f = page.dir.join(".capikoma").join("detect").join(&page.chapter).join(format!("{}.json", page.page));
    let v: Value = serde_json::from_slice(&std::fs::read(f).ok()?).ok()?;
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let zones: Vec<[f64; 4]> = v["items"]
        .as_array()?
        .iter()
        .filter_map(|it| {
            let b = it["box"].as_array()?;
            let n = |i: usize| b.get(i).and_then(Value::as_f64);
            Some([n(0)? / w, n(1)? / h, n(2)? / w, n(3)? / h])
        })
        .filter(|z| z[2] > z[0] && z[3] > z[1])
        .collect();
    (!zones.is_empty()).then_some(zones)
}

/// `GET /api/page/regen?p=`: whether it runs here, the presets and the models with what each charges and takes (estimates).
pub(crate) async fn info(State(app): S, Query(q): Query<Q>) -> R {
    let _ = &q.p;
    let models: Vec<Value> = MODELS
        .iter()
        .map(|m| {
            json!({"id": m.id, "label": m.label, "said": m.said, "side": m.side, "charge": crate::credits::price(m.usd), "secs": m.secs,
                   "big_side": m.big.map(|b| b.1), "big_charge": m.big.map(|_| crate::credits::price(m.usd * BIG_COST))})
        })
        .collect();
    let presets: Vec<Value> = PRESETS.iter().map(|p| json!({"id": p.id, "label": p.label, "prompt": p.prompt, "from": p.from})).collect();
    Ok(Json(json!({"configured": key_of(&app.cfg.root).is_some(), "models": models, "presets": presets, "back": crate::genfill::FAILED_BACK, "big_from": BIG_FROM})))
}

fn next_run() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    now_ms() * 1000 + N.fetch_add(1, Ordering::Relaxed) % 1000
}

/// A generation under way or finished, kept until the app takes it (Cloudflare closes a request at 100 s, and the
/// slowest model takes about that: the POST starts it and answers at once, the app asks for it until it's there). On disk
/// in the server's state, not in memory: a deploy runs two containers for a while, and the question can reach the other.
#[derive(Clone, serde::Serialize, Deserialize)]
#[serde(tag = "state")]
enum Run {
    Working { project: String, since: u64 },
    Done { project: String, at: u64, answer: Value },
    Failed { project: String, at: u64, status: u16, error: String },
}

/// How long a finished run waits for the app to take it.
const KEEP_MS: u64 = 30 * 60 * 1000;

fn runs_dir(app: &App) -> std::path::PathBuf {
    app.cfg.state_dir().join("regen-runs")
}

fn save_run(app: &App, id: u64, r: &Run) {
    let dir = runs_dir(app);
    let _ = std::fs::create_dir_all(&dir);
    let (tmp, path) = (dir.join(format!("{id}.tmp")), dir.join(format!("{id}.json")));
    if std::fs::write(&tmp, serde_json::to_vec(r).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
    // (the old ones gone: a run nobody came for)
    if let Ok(rd) = std::fs::read_dir(&dir) {
        let now = std::time::SystemTime::now();
        for e in rd.flatten() {
            let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| now.duration_since(t).ok()).is_some_and(|d| d.as_millis() as u64 > 2 * KEEP_MS);
            if old {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

fn load_run(app: &App, id: u64) -> Option<Run> {
    serde_json::from_slice(&std::fs::read(runs_dir(app).join(format!("{id}.json"))).ok()?).ok()
}

fn drop_run(app: &App, id: u64) {
    let _ = std::fs::remove_file(runs_dir(app).join(format!("{id}.json")));
}

/// `POST /api/page/regen?p=&ch=&pg=`: `{png, model, prompt}`. -> `{run}` at once (the generation goes on here; `GET
/// /api/page/regen/run?p=&run=` answers it), or why it can't start, in Spanish (nothing charged then).
pub(crate) async fn generate(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(b): Json<Body>) -> R {
    let page = Page::new(&app.cfg, &q.p, &q.ch, &q.pg)?;
    crate::projectcfg::paid_ok(&app, &q.p)?;
    let m = model(&b.model).ok_or_else(|| err(StatusCode::BAD_REQUEST, "Ese modelo no está disponible."))?;
    if b.prompt.trim().is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "Escribe qué quieres que haga el modelo."));
    }
    let png = base64::engine::general_purpose::STANDARD.decode(b.png.trim()).map_err(|_| err(StatusCode::BAD_REQUEST, "bad png"))?;
    let img = image::load_from_memory(&png).map_err(|_| err(StatusCode::BAD_REQUEST, "La página no se pudo leer."))?.to_rgb8();
    let (w, h) = img.dimensions();
    if w.max(h) > SEND_MAX || w.min(h) < 64 {
        return Err(err(StatusCode::BAD_REQUEST, format!("La página debe llegar al tamaño del modelo (hasta {SEND_MAX} px de lado).")));
    }
    let Some(key) = key_of(&app.cfg.root) else {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "Regenerar con IA no está configurado en este servidor. No se cobró nada."));
    };
    // (checked before any model call, charged after)
    let payer = pay::start(&app, access.user, &who.0, &q.p)?;
    let id = next_run();
    let ratio = closest_ratio(m.ratios, w, h);
    let big = w.max(h) > m.side;
    let body = request_body(m, &prompt_for(&b.prompt, crate::genfill::is_gray(&img)), &png, ratio, big);
    save_run(&app, id, &Run::Working { project: q.p.clone(), since: now_ms() });
    let project = q.p.clone();
    let zones = PRESETS.iter().find(|p| p.id == b.preset && p.from == "clean").and_then(|_| text_zones(&page));
    tokio::spawn(async move {
        let done = run_model(&app, &page, &payer, m, &key, &body, id, big).await.map(|mut a| {
            if let Some(z) = &zones {
                a["zones"] = json!(z);
            }
            a
        });
        let at = now_ms();
        let r = match done {
            Ok(answer) => Run::Done { project, at, answer },
            Err((status, error)) => Run::Failed { project, at, status, error },
        };
        save_run(&app, id, &r);
    });
    Ok(Json(json!({"run": id.to_string(), "secs": m.secs})))
}

#[derive(Deserialize)]
pub(crate) struct RunQ {
    p: String,
    run: String,
}

/// `GET /api/page/regen/run?p=&run=`: `{state: "working", secs}`, `{state: "done", png, charge, scan, left, model}` (taken:
/// asked again, it's gone) or the error the generation ended in.
pub(crate) async fn run(State(app): S, Query(q): Query<RunQ>) -> R {
    let id: u64 = q.run.parse().map_err(|_| err(StatusCode::BAD_REQUEST, "bad run"))?;
    let same = |p: &str| p == q.p;
    match load_run(&app, id) {
        Some(Run::Working { project, since }) if same(&project) => Ok(Json(json!({"state": "working", "secs": now_ms().saturating_sub(since) / 1000}))),
        Some(Run::Done { project, answer, .. }) if same(&project) => {
            drop_run(&app, id);
            let mut a = answer;
            a["state"] = json!("done");
            Ok(Json(a))
        }
        Some(Run::Failed { project, status, error, .. }) if same(&project) => {
            drop_run(&app, id);
            Err(err(StatusCode::from_u16(status).unwrap_or(StatusCode::SERVICE_UNAVAILABLE), error))
        }
        _ => Err(err(StatusCode::NOT_FOUND, "Esa generación ya no está en el servidor (se reinició o ya se entregó). Si se cobró, lo verás en la facturación del scan.")),
    }
}

/// The model asked and its try charged (a failed one too, half of it given back). -> the answer, or (status, why).
#[allow(clippy::too_many_arguments)]
async fn run_model(app: &App, page: &Page, payer: &Payer, m: &'static Model, key: &str, body: &Value, id: u64, big: bool) -> Result<Value, (u16, String)> {
    let busy = StatusCode::SERVICE_UNAVAILABLE.as_u16();
    let (status, bytes) = call_model_for(key, body, TIMEOUT_SECS)
        .await
        .map_err(|_| (busy, "No se pudo contactar con el servicio de imágenes o tardó demasiado. Si el modelo alcanzó a cobrar, lo verás en la facturación del scan. Prueba otra vez.".to_string()))?;
    let reply = read_reply(status, &bytes);
    let est = if big { m.usd * BIG_COST } else { m.usd };
    let usd = match &reply {
        Reply::Image { usd, .. } => usd.unwrap_or(est),
        Reply::Nothing { usd, .. } => *usd,
    };
    if usd > 0.0 {
        write_spend(page, id, usd, payer, m.id).map_err(|e| (500u16, format!("No se pudo anotar el cobro: {e}")))?;
    }
    let out = match reply {
        Reply::Image { bytes, .. } => bytes,
        Reply::Nothing { reason, .. } => {
            tracing::warn!("regen: no image from {} (status {status}, US$ {usd})", m.id);
            let why = match reason {
                Refusal::Refused => "El modelo no generó la imagen: puede haber rechazado la página o lo que pediste.",
                Refusal::Busy => "El servicio de imágenes no pudo responder, prueba otra vez o con otro modelo.",
            };
            return Err((busy, failed_said(app, payer, usd, id, why)));
        }
    };
    if image::load_from_memory(&out).is_err() {
        return Err((busy, failed_said(app, payer, usd, id, "El modelo devolvió una imagen que no se pudo leer.")));
    }
    let left = crate::api::credits_left(app, &payer.wallet);
    let charge = if usd > 0.0 { crate::credits::price(usd) } else { 0.0 };
    Ok(json!({"png": base64::engine::general_purpose::STANDARD.encode(&out), "charge": charge, "scan": payer.scan_name, "left": left, "model": m.label}))
}

fn write_spend(page: &Page, id: u64, usd: f64, payer: &Payer, model: &str) -> anyhow::Result<()> {
    use std::io::Write as _;
    let line = json!({"at": now_ms(), "day": crate::api::chrono_day(), "page": format!("{}/{}", page.chapter, page.page), "what": "regen", "model": model, "run": id.to_string(), "call": "regen", "usd": usd, "wallet": payer.wallet, "by": payer.who});
    let dir = page.dir.join(".capikoma");
    std::fs::create_dir_all(&dir)?;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("ai-spend.jsonl"))?;
    writeln!(f, "{line}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ratio_is_the_models_closest_to_the_page() {
        assert_eq!(closest_ratio(FLUX_RATIOS, 1725, 2475), "5:7", "a manga page, 0.70");
        assert_eq!(closest_ratio(GEMINI_RATIOS, 1725, 2475), "2:3");
        assert_eq!(closest_ratio(OPENAI_RATIOS, 13800, 9900), "4:3", "a spread");
        assert_eq!(closest_ratio(GROK_RATIOS, 800, 8000), "9:20", "a long strip goes to the longest it takes");
    }

    #[test]
    fn the_request_carries_what_each_model_takes() {
        let flux = model(crate::genfill::MODEL).unwrap();
        let b = request_body(flux, "p", b"PNG", "5:7", false);
        assert_eq!(request_body(flux, "p", b"PNG", "5:7", true)["resolution"], "4K", "a big page at its bigger size");
        assert_eq!((b["resolution"].as_str(), b["aspect_ratio"].as_str(), b.get("quality")), (Some("2K"), Some("5:7"), None));
        let gpt = model("openai/gpt-image-2.5-sunburst").unwrap();
        let b = request_body(gpt, "p", b"PNG", "2:3", true);
        assert_eq!((b.get("resolution"), b["quality"].as_str()), (None, Some("high")));
        assert!(b["input_references"][0]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
    }

    #[test]
    fn every_model_is_one_the_owner_named_with_an_estimate() {
        let ids: Vec<&str> = MODELS.iter().map(|m| m.id).collect();
        for id in ["google/gemini-3.1-flash-image", "google/gemini-nano-banana-2.1", "x-ai/grok-imagine-image-2.0", "openai/gpt-image-2.5-sunburst", "openai/gpt-image-2.5-flare"] {
            assert!(ids.contains(&id), "{id}");
        }
        assert_eq!(MODELS[0].id, crate::genfill::MODEL, "Relleno generativo's model first");
        assert!(MODELS.iter().all(|m| m.usd > 0.0 && m.secs > 0 && m.side <= SEND_MAX && !m.ratios.is_empty()));
        assert_eq!(PRESETS[0].id, "textos-sfx", "the one the owner said matters most comes first");
        assert!(PRESETS.iter().all(|p| p.from == "clean" || p.from == "base"));
    }

    #[test]
    fn a_cleaning_preset_answers_where_the_texts_are() {
        let dir = std::env::temp_dir().join(format!("capikoma-regen-zones-{}", std::process::id()));
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "006".into(), dir: dir.clone() };
        assert_eq!(text_zones(&page), None, "nothing read yet");
        std::fs::create_dir_all(dir.join("raw/c1")).unwrap();
        image::RgbImage::new(200, 400).save(dir.join("raw/c1/006.png")).unwrap();
        let det = dir.join(".capikoma/detect/c1");
        std::fs::create_dir_all(&det).unwrap();
        std::fs::write(det.join("006.json"), r#"{"items": [{"box": [20, 40, 120, 200]}, {"box": [5, 5, 5, 9]}, {"text": "no box"}]}"#).unwrap();
        assert_eq!(text_zones(&page), Some(vec![[0.1, 0.1, 0.6, 0.5]]), "as shares of the raw, empty boxes left out");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_prompt_asks_to_keep_the_rest_and_the_page_black_and_white() {
        let p = prompt_for("  quita el texto  ", true);
        assert!(p.starts_with("quita el texto ") && p.contains("Do not crop") && p.contains("black and white"));
        assert!(!prompt_for("x", false).contains("black and white"));
    }
}
