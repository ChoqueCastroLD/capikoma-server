//! Relleno generativo: a square of the clean view repainted by an image model through OpenRouter's images route, in the
//! app's cleaning stage only. The app sends the square's PNG, this checks access and the start rule on the work's scan
//! (api.rs `pay`: a refusal means no model call), asks the model, charges the real cost to the scan's Capikoma balance by
//! its spend line like every paid call, and answers the picture at exactly the square's size. The app feathers it and lays it on the page.
//! The model repaints the whole square: nothing outside it is ever touched here. Prompts, pictures and keys are never
//! logged.

use crate::api::{err, pay, Access, ApiError, Who};
use crate::credits::Payer;
use crate::library::Page;
use crate::store::now_ms;
use crate::App;
use anyhow::Context as _;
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

pub const MODEL: &str = "black-forest-labs/flux-3-image-klein";
const ROUTE: &str = "https://openrouter.ai/api/v1/images";
const KEY_FILE: &str = ".openrouter_fill_key";
const KEY_ENV: &str = "CAPIKOMA_OPENROUTER_FILL_KEY";
/// How long a generation is waited for.
const TIMEOUT_SECS: u64 = 150;
/// The smallest square the model takes (Black Forest Labs answers 422 under 256 px).
pub const MIN_SIDE: u32 = 256;
/// The largest side the model paints without the result being enlarged: bigger squares aren't taken.
pub const MAX_SIDE: u32 = 2048;
const PROMPT_MAX: usize = 400;

/// What the model is asked for, per side it paints at: the side, its `resolution`, what one call costs us (US$, measured
/// 2026-11-10 from `usage.cost`).
pub const RESOLUTIONS: [(u32, &str, f64); 4] = [(768, "768", 0.008), (1024, "1K", 0.009), (1536, "1.5K", 0.011), (2048, "2K", 0.014)];

const STYLE: &str = "in the same drawing style as the rest of this comic page, with the same line weight, screentones and shading. Do not add any text, lettering, speech balloons or signature.";
/// A black and white page's: the model otherwise answers soft grey.
const STYLE_BW: &str = "in the same drawing style as the rest of this black and white manga page. Keep the drawing's lines, shapes and screentone where they are; where you repaint, continue the screentone with exactly its pattern, spacing and angle, in crisp black ink on white paper with the same line weight. No flat grey areas, no grey wash, no blur, no colour. Do not add any text, lettering, speech balloons or signature.";

/// The smallest resolution at or above a square's side: never asked for less, so the result is only ever brought down.
/// None: bigger than the model paints.
pub fn resolution_for(side: u32) -> Option<(u32, &'static str, f64)> {
    RESOLUTIONS.iter().find(|(s, _, _)| *s >= side).copied()
}

/// The model's prompt: what the person wrote and the style requirement (a black and white manga's when the square is
/// grey, `gray`); nothing written, continue the artwork.
pub fn prompt_for(text: &str, gray: bool) -> String {
    let (page, style) = if gray { ("a black and white manga page", STYLE_BW) } else { ("a comic page", STYLE) };
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return format!("This is a square cut from {page}. Remove every letter, word and sound effect in it and paint what is behind them, continuing the surrounding artwork across the whole square, {style}");
    }
    let text: String = text.chars().take(PROMPT_MAX).collect();
    format!("This is a square cut from {page}. Paint in this square: {text}. Paint it {style}")
}

/// Whether a square is grey (a black and white page): nearly every pixel's three channels within a few levels.
pub fn is_gray(img: &image::RgbImage) -> bool {
    let n = img.pixels().len().max(1);
    let colour = img.pixels().filter(|p| p.0.iter().max().unwrap_or(&0) - p.0.iter().min().unwrap_or(&0) > 12).count();
    colour * 100 <= n
}

fn luma(p: &image::Rgb<u8>) -> u8 {
    ((u32::from(p.0[0]) * 299 + u32::from(p.0[1]) * 587 + u32::from(p.0[2]) * 114) / 1000) as u8
}

/// How wide the ring is whose levels the fill is matched to: the square's own edge, the page around what's repainted.
pub fn ring_px(side: u32) -> u32 {
    (side / 12).clamp(8, 48)
}

/// The levels of a square: its black point (the 2nd percentile of the whole square, the ink) and its white point (the
/// 98th of its ring, the paper).
fn levels(img: &image::RgbImage) -> (f64, f64) {
    let side = img.width().min(img.height());
    let r = ring_px(side);
    let mut all = [0u64; 256];
    let mut ring = [0u64; 256];
    for (x, y, p) in img.enumerate_pixels() {
        let l = usize::from(luma(p));
        all[l] += 1;
        if x.min(y).min(img.width() - 1 - x).min(img.height() - 1 - y) < r {
            ring[l] += 1;
        }
    }
    let pct = |h: &[u64; 256], q: f64| {
        let n: u64 = h.iter().sum();
        let want = (n as f64 * q).ceil() as u64;
        let mut acc = 0;
        for (i, c) in h.iter().enumerate() {
            acc += c;
            if acc >= want.max(1) {
                return i as f64;
            }
        }
        255.0
    };
    (pct(&all, 0.02), pct(&ring, 0.98))
}

/// The model's square on the page's terms: grey when the page is, and its levels brought to the original square's
/// (black point to black point, white point to white point), so it is neither washed out nor harder than around it.
pub fn settle(orig: &image::RgbImage, mut gen: image::RgbImage) -> image::RgbImage {
    let gray = is_gray(orig);
    if gray {
        for p in gen.pixels_mut() {
            let l = luma(p);
            p.0 = [l, l, l];
        }
    }
    let ((lo_o, hi_o), (lo_g, hi_g)) = (levels(orig), levels(&gen));
    // (a flat square, or a model that answered one: nothing to stretch)
    if hi_g - lo_g < 16.0 || hi_o - lo_o < 16.0 {
        return gen;
    }
    let k = (hi_o - lo_o) / (hi_g - lo_g);
    for p in gen.pixels_mut() {
        for c in p.0.iter_mut() {
            *c = ((f64::from(*c) - lo_g) * k + lo_o).round().clamp(0.0, 255.0) as u8;
        }
    }
    gen
}

/// How far apart the model's square and the original must be (luma, both a little blurred) to count as changed there.
const CHANGED: i16 = 24;
/// How far a change reaches past where it shows (px), the letters' halo with it.
const CHANGE_GROW: u32 = 7;

fn gray_of(img: &image::RgbImage) -> image::GrayImage {
    image::GrayImage::from_fn(img.width(), img.height(), |x, y| image::Luma([luma(img.get_pixel(x, y))]))
}

/// A square kernel's max (`grow`) or min over a 0/1 mask, `r` px each way.
fn spread(m: &[u8], w: usize, h: usize, r: usize, grow: bool) -> Vec<u8> {
    let pick = |a: u8, b: u8| if grow { a.max(b) } else { a.min(b) };
    let mut row = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = m[y * w + x];
            for k in x.saturating_sub(r)..=(x + r).min(w - 1) {
                v = pick(v, m[y * w + k]);
            }
            row[y * w + x] = v;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = row[y * w + x];
            for k in y.saturating_sub(r)..=(y + r).min(h - 1) {
                v = pick(v, row[k * w + x]);
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// The model's square laid only where it changed something (the letters it took out, what it drew), grown a little and
/// blended; everywhere else the original's own pixels stay: a screentone around the letters is kept exactly, never the
/// model's softer copy of it (Hiyoku p012's striped tone, flattened inside the square).
pub fn keep_changes(orig: &image::RgbImage, gen: &image::RgbImage) -> image::RgbImage {
    let (w, h) = orig.dimensions();
    if gen.dimensions() != (w, h) {
        return gen.clone();
    }
    let (a, b) = (image::imageops::blur(&gray_of(orig), 1.5), image::imageops::blur(&gray_of(gen), 1.5));
    let m: Vec<u8> = a.pixels().zip(b.pixels()).map(|(p, q)| u8::from((i16::from(p.0[0]) - i16::from(q.0[0])).abs() > CHANGED)).collect();
    let (wu, hu) = (w as usize, h as usize);
    // (a lone speck of difference is resampling, not a change)
    let m = spread(&spread(&m, wu, hu, 1, false), wu, hu, 1, true);
    let m = spread(&m, wu, hu, CHANGE_GROW as usize, true);
    let alpha = image::imageops::blur(&image::GrayImage::from_raw(w, h, m.iter().map(|v| v * 255).collect()).expect("size"), 2.0);
    let mut out = orig.clone();
    for (x, y, o) in out.enumerate_pixels_mut() {
        let k = f64::from(alpha.get_pixel(x, y).0[0]) / 255.0;
        let g = gen.get_pixel(x, y);
        for c in 0..3 {
            o.0[c] = (f64::from(g.0[c]) * k + f64::from(o.0[c]) * (1.0 - k)).round() as u8;
        }
    }
    out
}

/// The share of a square that is screentone or a fine pattern: pixels whose 7 px neighbourhood is mid grey on average
/// with strong ups and downs that come again and again across it (dots, hatching, lines close together). Flat paper,
/// solid black and plain art lines aren't.
pub fn pattern_share(img: &image::RgbImage) -> f64 {
    let g = gray_of(img);
    let (w, h) = (g.width() as usize, g.height() as usize);
    if w < 8 || h < 8 {
        return 0.0;
    }
    // (sums and sums of squares, integral)
    let mut s1 = vec![0f64; (w + 1) * (h + 1)];
    let mut s2 = vec![0f64; (w + 1) * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let v = f64::from(g.get_pixel(x as u32, y as u32).0[0]);
            let i = (y + 1) * (w + 1) + x + 1;
            s1[i] = v + s1[i - 1] + s1[i - w - 1] - s1[i - w - 2];
            s2[i] = v * v + s2[i - 1] + s2[i - w - 1] - s2[i - w - 2];
        }
    }
    let r = 3usize;
    let mut tone = 0usize;
    let mut all = 0usize;
    for y in r..h - r {
        for x in r..w - r {
            let (x0, y0, x1, y1) = (x - r, y - r, x + r + 1, y + r + 1);
            let at = |s: &[f64]| s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0];
            let n = ((2 * r + 1) * (2 * r + 1)) as f64;
            let mean = at(&s1) / n;
            let sd = (at(&s2) / n - mean * mean).max(0.0).sqrt();
            all += 1;
            if (60.0..=215.0).contains(&mean) && sd > 25.0 && crossings(|i| f64::from(g.get_pixel(i as u32, y as u32).0[0]), x, w, mean) + crossings(|i| f64::from(g.get_pixel(x as u32, i as u32).0[0]), y, h, mean) >= 4 {
                tone += 1;
            }
        }
    }
    tone as f64 / all.max(1) as f64
}

/// How often a row or a column (`at(i)`) crosses `mean` within 4 px of `c` (of `n`): a tone or hatching crosses it again
/// and again, a single line twice.
fn crossings(at: impl Fn(usize) -> f64, c: usize, n: usize, mean: f64) -> u32 {
    let (a, b) = (c.saturating_sub(4), (c + 4).min(n - 1));
    let mut k = 0;
    let mut was = at(a) > mean;
    for i in a + 1..=b {
        let now = at(i) > mean;
        k += u32::from(now != was);
        was = now;
    }
    k
}

/// From this share of screentone on (Hiyoku p012's striped coat 15 %, speed lines, hair and paper 2 to 6 %), a square
/// is said to cover a pattern: the app warns before generating, the agent
/// API refuses it (Relleno generativo repaints a tone softer and flatter than it is).
pub const PATTERN_WARN: f64 = 0.12;

/// OpenRouter's images route body for a square.
pub fn request_body(prompt: &str, png: &[u8], resolution: &str) -> Value {
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png));
    json!({"model": MODEL, "prompt": prompt, "aspect_ratio": "1:1", "resolution": resolution, "input_references": [{"type": "image_url", "image_url": {"url": url}}]})
}

/// What the model answered.
#[derive(Debug, PartialEq)]
pub enum Reply {
    Image { bytes: Vec<u8>, usd: Option<f64> },
    /// It gave no image, or it couldn't be read as one. `usd`: what it still cost us, charged when above 0.
    Nothing { usd: f64, reason: Refusal },
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Refusal {
    /// The model or its filter wouldn't paint it.
    Refused,
    /// The provider is saturated or broken, or a limit of ours.
    Busy,
}

/// OpenRouter's answer read: the picture and its cost, or why not.
pub fn read_reply(status: u16, body: &[u8]) -> Reply {
    let v: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let usd = v["usage"]["cost"].as_f64().filter(|c| *c >= 0.0);
    if (200..300).contains(&status) {
        let bytes = v["data"][0]["b64_json"].as_str().and_then(|b| base64::engine::general_purpose::STANDARD.decode(b.trim()).ok()).filter(|b| !b.is_empty());
        return match bytes {
            Some(bytes) => Reply::Image { bytes, usd },
            None => Reply::Nothing { usd: usd.unwrap_or(0.0), reason: Refusal::Refused },
        };
    }
    let reason = if status == 400 || status == 422 { Refusal::Refused } else { Refusal::Busy };
    Reply::Nothing { usd: usd.unwrap_or(0.0), reason }
}

/// A square PNG sent by the app: its side.
pub fn square_side(png: &[u8]) -> Result<u32, String> {
    if png.len() < 8 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("no es un PNG".into());
    }
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(png)).with_guessed_format().map_err(|e| e.to_string())?.into_dimensions().map_err(|e| e.to_string())?;
    if w != h {
        return Err(format!("no es cuadrada: {w} x {h}"));
    }
    Ok(w)
}

/// The model's picture at exactly the original square's size (cut to a centred square, brought to the size), settled on
/// the page's terms (`settle`).
pub fn fit(bytes: &[u8], orig: &image::RgbImage) -> anyhow::Result<image::RgbImage> {
    let side = orig.width();
    let img = image::load_from_memory(bytes).context("the model's picture")?.to_rgb8();
    let (w, h) = img.dimensions();
    let min = w.min(h);
    let cut = if w == h { img } else { image::imageops::crop_imm(&img, (w - min) / 2, (h - min) / 2, min, min).to_image() };
    let out = if cut.width() == side { cut } else { image::imageops::resize(&cut, side, side, image::imageops::FilterType::Lanczos3) };
    Ok(keep_changes(orig, &settle(orig, out)))
}

fn png_of(img: &image::RgbImage) -> anyhow::Result<Vec<u8>> {
    use image::ImageEncoder as _;
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png).write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)?;
    Ok(png)
}

pub(crate) fn key_of(root: &std::path::Path) -> Option<String> {
    if let Ok(k) = std::env::var(KEY_ENV) {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    let k = std::fs::read_to_string(root.join(KEY_FILE)).ok()?;
    let k = k.trim();
    (!k.is_empty()).then(|| k.to_string())
}

/// One call to the images route. -> its status and body. Nothing about it is logged here but its status.
pub async fn call_model(key: &str, body: &Value) -> anyhow::Result<(u16, Vec<u8>)> {
    call_model_for(key, body, TIMEOUT_SECS).await
}

/// One call to the images route, waiting up to `secs` (a whole page in a slow model takes minutes).
pub async fn call_model_for(key: &str, body: &Value, secs: u64) -> anyhow::Result<(u16, Vec<u8>)> {
    let r = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(secs))
        .build()?
        .post(std::env::var("CAPIKOMA_OPENROUTER_BASE").ok().filter(|u| !u.is_empty()).map_or_else(|| ROUTE.to_string(), |b| format!("{}/v1/images", b.trim_end_matches('/'))))
        .bearer_auth(key)
        .header("User-Agent", "Capikoma")
        .header("HTTP-Referer", "https://capichan.com/capikoma")
        .header("X-Title", "Capikoma")
        .json(body)
        .send()
        .await?;
    let status = r.status().as_u16();
    let bytes = r.bytes().await?.to_vec();
    Ok((status, bytes))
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
    /// The square's PNG, base64.
    png: String,
    #[serde(default)]
    prompt: String,
}

/// `GET /api/page/genfill?p=`: whether the tool can run here, its limits and what each size costs. The estimate is the
/// real cost by `credits::price`.
pub(crate) async fn info(State(app): S, Query(q): Query<Q>) -> R {
    let _ = &q.p;
    let sides: Vec<Value> = RESOLUTIONS.iter().map(|(side, _, usd)| json!({"side": side, "charge": crate::credits::price(*usd)})).collect();
    Ok(Json(json!({"configured": key_of(&app.cfg.root).is_some(), "min": MIN_SIDE, "max": MAX_SIDE, "sides": sides})))
}

const NOT_SET_UP: &str = "El Relleno generativo no está configurado en este servidor. No se cobró nada.";

fn next_run() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    now_ms() * 1000 + N.fetch_add(1, Ordering::Relaxed) % 1000
}

/// `POST /api/page/genfill?p=&ch=&pg=`: `{png, prompt}`. -> `{png, side, charge, scan, left}`, or why not, in Spanish.
pub(crate) async fn generate(State(app): S, who: Who, access: Access, Query(q): Query<Q>, Json(b): Json<Body>) -> R {
    let page = Page::new(&app.cfg, &q.p, &q.ch, &q.pg)?;
    crate::projectcfg::paid_ok(&app, &q.p)?;
    let png = base64::engine::general_purpose::STANDARD.decode(b.png.trim()).map_err(|_| err(StatusCode::BAD_REQUEST, "bad png"))?;
    let side = square_side(&png).map_err(|e| err(StatusCode::BAD_REQUEST, format!("El recorte {e}.")))?;
    if !(MIN_SIDE..=MAX_SIDE).contains(&side) {
        return Err(err(StatusCode::BAD_REQUEST, format!("El cuadrado debe medir entre {MIN_SIDE} y {MAX_SIDE} px de lado.")));
    }
    let Some(key) = key_of(&app.cfg.root) else {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, NOT_SET_UP));
    };
    let Some((_, res, measured)) = resolution_for(side) else {
        return Err(err(StatusCode::BAD_REQUEST, format!("El cuadrado debe medir hasta {MAX_SIDE} px de lado.")));
    };
    // (checked before any model call, charged after)
    let payer = pay::start(&app, access.user, &who.0, &q.p)?;
    let id = next_run();
    let orig = image::load_from_memory(&png).map_err(|_| err(StatusCode::BAD_REQUEST, "El recorte no se pudo leer."))?.to_rgb8();
    let body = request_body(&prompt_for(&b.prompt, is_gray(&orig)), &png, res);
    let (status, bytes) = match call_model(&key, &body).await {
        Ok(r) => r,
        Err(_) => {
            return Err(err(StatusCode::SERVICE_UNAVAILABLE, "No se pudo contactar con el servicio de imágenes. No se cobró nada, prueba otra vez."));
        }
    };
    // (whatever came back, what OpenRouter billed is charged now, an image or not: its cost one line of the work's spending)
    let reply = read_reply(status, &bytes);
    let usd = match &reply {
        Reply::Image { usd, .. } => usd.unwrap_or(measured),
        Reply::Nothing { usd, .. } => *usd,
    };
    let charge = if usd > 0.0 {
        write_spend(&page, id, usd, &payer).map_err(ApiError::from)?;
        crate::credits::price(usd)
    } else {
        0.0
    };
    let failed = |said: &str| failed_said(&app, &payer, usd, id, said);
    let bytes = match reply {
        Reply::Image { bytes, .. } => bytes,
        Reply::Nothing { reason, .. } => {
            tracing::warn!("genfill: no image (status {status}, US$ {usd})");
            let says = match reason {
                Refusal::Refused => failed("El modelo no pintó nada: puede haber rechazado la imagen o lo que pediste."),
                Refusal::Busy => failed("El servicio de imágenes no pudo responder, prueba otra vez."),
            };
            return Err(err(StatusCode::SERVICE_UNAVAILABLE, says));
        }
    };
    let out = match fit(&bytes, &orig).and_then(|i| png_of(&i)) {
        Ok(o) => o,
        Err(_) => return Err(err(StatusCode::SERVICE_UNAVAILABLE, failed("El modelo devolvió una imagen que no se pudo leer, prueba otra vez."))),
    };
    let left = crate::api::credits_left(&app, &payer.wallet);
    Ok(Json(json!({"png": base64::engine::general_purpose::STANDARD.encode(&out), "side": side, "charge": charge, "scan": payer.scan_name, "left": left})))
}

/// How wide the feather is that blends a square into the page, from its side (the app's `genfill::feather_px`).
pub fn feather_px(side: u32) -> u32 {
    (side / 64).clamp(3, 8)
}

/// A pixel's opacity `d` pixels in from the nearest edge, of a feather `f` wide (the app's `feather_alpha`).
pub fn feather_alpha(d: u32, f: u32) -> u8 {
    if d >= f {
        255
    } else {
        ((u64::from(d) + 1) * 255 / (u64::from(f) + 1)) as u8
    }
}

/// The square an agent's box becomes: its longer side, centred on it, inside the page (`w`, `h`) and within the
/// sizes the model paints. -> x, y, side (the view's px), or why not.
pub fn agent_square(b: &[f64], k: f64, w: u32, h: u32) -> Result<(u32, u32, u32), String> {
    let [x0, y0, x1, y1] = <[f64; 4]>::try_from(b).map_err(|_| "`box`: [x0, y0, x1, y1] in raw px".to_string())?;
    if x1 <= x0 || y1 <= y0 {
        return Err("`box`: x1 > x0 and y1 > y0".into());
    }
    let side = (((x1 - x0).max(y1 - y0)) * k).round() as u32;
    // (the model refuses a picture under 256 px: a smaller zone takes the square around it)
    let side = side.max(MIN_SIDE).min(w.min(h));
    if side > MAX_SIDE {
        return Err(format!("the square would be {side} px: at most {MAX_SIDE}, take a smaller zone"));
    }
    if side < MIN_SIDE {
        return Err(format!("the page is smaller than {MIN_SIDE} px"));
    }
    let (cx, cy) = ((x0 + x1) / 2.0 * k, (y0 + y1) / 2.0 * k);
    let x = (cx - side as f64 / 2.0).round().clamp(0.0, (w - side) as f64) as u32;
    let y = (cy - side as f64 / 2.0).round().clamp(0.0, (h - side) as f64) as u32;
    Ok((x, y, side))
}

/// Relleno generativo for an agent (`POST /agent/v1/genfill`), the same model, price and charge as the app's: the clean
/// view's square around `box` (raw px) repainted, feathered into the page and laid as its own retouch layer by the
/// page's queue (`clean_image`, as the app's retouch: a person reverts it like theirs). -> `{job, square, charge, scan, left}`.
pub(crate) async fn for_agent(app: &Arc<App>, page: &Page, bx: &[f64], prompt: &str, payer: &Payer, by: &str, yes: impl FnOnce() -> Result<(), ApiError>) -> Result<Value, ApiError> {
    let Some(key) = key_of(&app.cfg.root) else {
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, "Relleno generativo isn't set up on this server: nothing was charged"));
    };
    let src = page.layer("clean").ok_or_else(|| err(StatusCode::CONFLICT, "the page has no clean view yet: clean it first"))?;
    let view = crate::images::open(&src)?.to_rgb8();
    let (rw, _) = page.raw_size().unwrap_or((view.width(), view.height()));
    let k = view.width() as f64 / rw.max(1) as f64;
    let (x, y, side) = agent_square(bx, k, view.width(), view.height()).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let crop = image::imageops::crop_imm(&view, x, y, side, side).to_image();
    // (over a screentone the model repaints it flatter than it is: never there, the guide's rule kept in code)
    let tone = pattern_share(&crop);
    if tone >= PATTERN_WARN {
        return Err(err(StatusCode::CONFLICT, format!("the square covers screentone or a pattern ({}% of it): Relleno generativo repaints it flat. Nothing was charged and your yes for it stands: use an AI mask for Manga LaMa (ai_mask, ai_remove) or clean_zone method \"pattern\"", (tone * 100.0).round())));
    }
    yes()?;
    let mut png = std::io::Cursor::new(vec![]);
    crop.write_to(&mut png, image::ImageFormat::Png).map_err(anyhow::Error::from)?;
    let Some((_, res, measured)) = resolution_for(side) else { return Err(err(StatusCode::BAD_REQUEST, format!("at most {MAX_SIDE} px"))) };
    let id = next_run();
    let body = request_body(&prompt_for(prompt, is_gray(&crop)), png.get_ref(), res);
    let (status, bytes) = call_model(&key, &body).await.map_err(|_| err(StatusCode::SERVICE_UNAVAILABLE, "the image service didn't answer: nothing was charged, try again later"))?;
    let reply = read_reply(status, &bytes);
    let usd = match &reply {
        Reply::Image { usd, .. } => usd.unwrap_or(measured),
        Reply::Nothing { usd, .. } => *usd,
    };
    if usd > 0.0 {
        write_spend(page, id, usd, payer).map_err(ApiError::from)?;
    }
    let Reply::Image { bytes, .. } = reply else {
        tracing::warn!("genfill for an agent: no image (status {status}, US$ {usd}): {}", String::from_utf8_lossy(&bytes[..bytes.len().min(300)]));
        let charged = if usd > 0.0 { format!("the provider still bills a failed try, so it was charged, and half of it ({}) went back to the scan", money(refund_failed(app, payer, usd, id))) } else { "nothing was charged".into() };
        return Err(err(StatusCode::SERVICE_UNAVAILABLE, format!("the model painted nothing (it may have refused the picture or the prompt); {charged}")));
    };
    let gen = match fit(&bytes, &crop) {
        Ok(g) => g,
        Err(_) => {
            let back = refund_failed(app, payer, usd, id);
            return Err(err(StatusCode::SERVICE_UNAVAILABLE, format!("the model's picture couldn't be read; it was charged and half of it ({}) went back to the scan", money(back))));
        }
    };
    // (feathered over the view, as the app lays it: the outermost ring faint, the inside whole)
    let mut after = view.clone();
    let f = feather_px(side);
    for (gx, gy, px) in gen.enumerate_pixels() {
        let d = gx.min(gy).min(side - 1 - gx).min(side - 1 - gy);
        let a = f64::from(feather_alpha(d, f)) / 255.0;
        let o = after.get_pixel_mut(x + gx, y + gy);
        for c in 0..3 {
            o.0[c] = (f64::from(px.0[c]) * a + f64::from(o.0[c]) * (1.0 - a)).round() as u8;
        }
    }
    let dir = page.dir.join(".capikoma").join("work").join("upload").join(&page.chapter);
    std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
    let (before_p, after_p) = (dir.join(format!("{}-gen{id}-before.png", page.page)), dir.join(format!("{}-gen{id}-clean.png", page.page)));
    view.save(&before_p).map_err(anyhow::Error::from)?;
    after.save(&after_p).map_err(anyhow::Error::from)?;
    let ops = json!([{"op": "clean_image", "path": after_p.to_string_lossy(), "before": before_p.to_string_lossy(), "add": true, "own": true}]);
    let job = app.queue.push_for(page, vec![crate::jobs::Step::Edit(ops)], by, None);
    let raw = |v: u32| (f64::from(v) / k).round();
    Ok(json!({"job": {"id": job.id, "state": job.state}, "square": [raw(x), raw(y), raw(x + side), raw(y + side)], "side": side, "charge": crate::credits::price(usd), "scan": payer.scan_name, "left": crate::api::credits_left(app, &payer.wallet)}))
}

/// The generation's spend line in the work's ai-spend.jsonl: the charge to its scan's balance.
/// The share of what a failed generation charged that comes back to the scan: the provider still bills us for a try the
/// model refused or broke, so it's charged, but half of it is given back (the owner's rule, 2026-11-19).
pub const FAILED_BACK: f64 = 0.5;

/// A failed try's refund, once per try (`run`): FAILED_BACK of what was charged back to the payer's balance. -> what came back.
pub(crate) fn refund_failed(app: &App, payer: &Payer, usd: f64, run: u64) -> f64 {
    if usd <= 0.0 {
        return 0.0;
    }
    let back = crate::credits::price(usd) * FAILED_BACK;
    let g = crate::credits::Grant {
        at: now_ms(),
        wallet: payer.wallet.clone(),
        usd: back,
        note: "Devolución del 50 % de una generación de imagen que el modelo rechazó o no pudo hacer".into(),
        by: "Capikoma".into(),
        key: format!("fallo-imagen:{run}"),
    };
    match app.credits.grant_once(g) {
        Ok(_) => back,
        Err(e) => {
            tracing::warn!("a failed generation's refund was not written: {e:#}");
            0.0
        }
    }
}

/// An amount as the app writes it: US$0.02, US$0.004 under a cent.
pub(crate) fn money(v: f64) -> String {
    if v > 0.0 && v < 0.01 { format!("US${v:.3}") } else { format!("US${v:.2}") }
}

/// What a failed generation says: why, then what it cost and what came back (or that nothing was charged).
pub(crate) fn failed_said(app: &App, payer: &Payer, usd: f64, run: u64, why: &str) -> String {
    if usd <= 0.0 {
        return format!("{why} No se cobró nada.");
    }
    let back = refund_failed(app, payer, usd, run);
    format!(
        "{why} El proveedor del modelo igual nos cobra los intentos fallidos, así que este intento se cobró ({}), pero se te devolvió automáticamente el 50 % ({}).",
        money(crate::credits::price(usd)),
        money(back)
    )
}

fn write_spend(page: &Page, id: u64, usd: f64, payer: &Payer) -> anyhow::Result<()> {
    use std::io::Write as _;
    let line = json!({"at": now_ms(), "day": crate::api::chrono_day(), "page": format!("{}/{}", page.chapter, page.page), "what": "genfill", "model": MODEL, "run": id.to_string(), "call": "genfill", "usd": usd, "wallet": payer.wallet, "by": payer.who});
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
    fn an_agents_box_becomes_a_square_inside_the_page() {
        assert_eq!(agent_square(&[100.0, 100.0, 300.0, 200.0], 1.0, 1000, 1400), Ok((72, 22, 256)), "its longer side, centred, at least 256");
        assert_eq!(agent_square(&[0.0, 0.0, 20.0, 20.0], 1.0, 1000, 1400), Ok((0, 0, MIN_SIDE)), "at least what the model takes, kept inside");
        assert_eq!(agent_square(&[950.0, 1350.0, 1000.0, 1400.0], 2.0, 2000, 2800).map(|s| (s.0 + s.2, s.1 + s.2)), Ok((2000, 2800)), "raw px times the page's scale, never past its edge");
        assert!(agent_square(&[0.0, 0.0, 3000.0, 3000.0], 1.0, 4000, 4000).is_err(), "never bigger than the model paints");
        assert!(agent_square(&[10.0, 10.0], 1.0, 100, 100).is_err());
        assert_eq!((feather_px(512), feather_alpha(0, 8), feather_alpha(8, 8)), (8, 28, 255), "the app's own feather, a few px");
    }

    #[test]
    fn the_resolution_is_the_smallest_at_or_above_the_side() {
        for (side, want) in [(256, "768"), (768, "768"), (769, "1K"), (1024, "1K"), (1025, "1.5K"), (1536, "1.5K"), (1537, "2K"), (2048, "2K")] {
            assert_eq!(resolution_for(side).unwrap().1, want, "{side}");
        }
        assert_eq!(resolution_for(2049), None, "never enlarged: bigger isn't taken");
    }

    #[test]
    fn the_body_is_the_images_route_s() {
        let b = request_body("pinta", b"\x89PNGxx", "1K");
        assert_eq!(b["model"], MODEL);
        assert_eq!(b["prompt"], "pinta");
        assert_eq!(b["aspect_ratio"], "1:1");
        assert_eq!(b["resolution"], "1K");
        assert_eq!(b["input_references"][0]["type"], "image_url");
        let url = b["input_references"][0]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
        assert_eq!(base64::engine::general_purpose::STANDARD.decode(url.split_once(',').unwrap().1).unwrap(), b"\x89PNGxx");
        assert_eq!(b.as_object().unwrap().len(), 5, "only what the route takes");
    }

    #[test]
    fn the_prompt_carries_the_style_and_never_asks_for_lettering() {
        let empty = prompt_for("   ", false);
        assert!(empty.contains("continuing the surrounding artwork") && empty.contains("Remove every letter") && empty.contains("Do not add any text") && !empty.contains("black and white"));
        let with = prompt_for("  un gato\nsobre el tejado ", false);
        assert!(with.contains("Paint in this square: un gato sobre el tejado.") && with.contains("Do not add any text") && with.contains("same drawing style"));
        assert_eq!(prompt_for(&"Z".repeat(900), false).matches('Z').count(), PROMPT_MAX);
        // (a grey square: a black and white manga's, its screentone and line weight kept, crisp, no grey wash)
        let bw = prompt_for("", true);
        for want in ["black and white manga", "screentone", "line weight", "crisp", "no grey wash", "Do not add any text"] {
            assert!(bw.contains(want), "{want}");
        }
    }

    #[test]
    fn the_answer_is_read() {
        let body = |bytes: &[u8], cost: Value| json!({"data": [{"b64_json": base64::engine::general_purpose::STANDARD.encode(bytes), "media_type": "image/jpeg"}], "usage": {"cost": cost}}).to_string().into_bytes();
        assert_eq!(read_reply(200, &body(b"abc", json!(0.009))), Reply::Image { bytes: b"abc".to_vec(), usd: Some(0.009) });
        assert_eq!(read_reply(200, &body(b"abc", Value::Null)), Reply::Image { bytes: b"abc".to_vec(), usd: None });
        assert_eq!(read_reply(200, br#"{"data":[],"usage":{"cost":0.009}}"#), Reply::Nothing { usd: 0.009, reason: Refusal::Refused });
        assert_eq!(read_reply(400, br#"{"error":{"message":"flagged"}}"#), Reply::Nothing { usd: 0.0, reason: Refusal::Refused });
        assert_eq!(read_reply(502, b"<html>"), Reply::Nothing { usd: 0.0, reason: Refusal::Busy });
        assert_eq!(read_reply(200, b"not json"), Reply::Nothing { usd: 0.0, reason: Refusal::Refused });
    }

    fn square_png(w: u32, h: u32) -> Vec<u8> {
        use image::ImageEncoder as _;
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(&mut out).write_image(&vec![200u8; (w * h * 3) as usize], w, h, image::ExtendedColorType::Rgb8).unwrap();
        out
    }

    fn rgb(side: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> image::RgbImage {
        image::RgbImage::from_fn(side, side, |x, y| image::Rgb(f(x, y)))
    }

    #[test]
    fn the_result_is_exactly_the_square_s_size() {
        let orig = rgb(300, |_, _| [200, 200, 200]);
        assert_eq!(fit(&square_png(1024, 1024), &orig).unwrap().dimensions(), (300, 300));
        assert_eq!(fit(&square_png(300, 300), &orig).unwrap().dimensions(), (300, 300));
        // (a model that answers another shape: a centred square of it)
        assert_eq!(fit(&square_png(1000, 600), &orig).unwrap().dimensions(), (300, 300));
        assert_eq!(square_side(&png_of(&orig).unwrap()).unwrap(), 300);
    }

    #[test]
    fn a_black_and_white_page_gets_its_fill_back_grey_at_its_own_levels() {
        // (the page: white paper, black ink lines; the model's: a soft warm grey wash of the same)
        let orig = rgb(256, |x, _| if x % 16 < 3 { [12, 12, 12] } else { [250, 250, 250] });
        let washed = rgb(256, |x, _| if x % 16 < 3 { [90, 80, 70] } else { [215, 205, 190] });
        assert!(is_gray(&orig) && !is_gray(&washed));
        let out = settle(&orig, washed);
        assert!(is_gray(&out), "grey again");
        let (ink, paper) = (out.get_pixel(1, 100).0, out.get_pixel(8, 100).0);
        assert!(ink[0] <= 16 && paper[0] >= 246, "the page's black and white points, not the wash: {ink:?} {paper:?}");
        assert!(ink.iter().all(|c| *c == ink[0]) && paper.iter().all(|c| *c == paper[0]));
        // (a colour page keeps its colour; a flat square isn't stretched)
        let colour = rgb(256, |x, _| if x % 16 < 3 { [200, 20, 20] } else { [250, 240, 200] });
        assert!(!is_gray(&colour));
        assert!(!is_gray(&settle(&colour, colour.clone())));
        let flat = rgb(256, |_, _| [250, 250, 250]);
        assert_eq!(settle(&flat, rgb(256, |_, _| [240, 240, 240])).get_pixel(5, 5).0, [240, 240, 240]);
    }

    #[test]
    fn only_what_the_model_changed_is_laid_and_a_tone_around_stays_the_page_s() {
        // (the page: a dotted tone, letters in the middle; the model: the letters gone, the tone softened everywhere)
        let tone = |x: u32, y: u32| if (x % 4 < 2) == (y % 4 < 2) { 20u8 } else { 235 };
        let orig = rgb(128, |x, y| if (48..80).contains(&x) && (56..72).contains(&y) { [0, 0, 0] } else { [tone(x, y); 3] });
        let gen = rgb(128, |x, y| { let v = 128 + (i16::from(tone(x, y)) - 128) / 3; [v as u8; 3] });
        let out = keep_changes(&orig, &gen);
        assert_eq!(out.get_pixel(8, 8), orig.get_pixel(8, 8), "the tone far from the letters is the page's own");
        assert_eq!(out.get_pixel(120, 120), orig.get_pixel(120, 120));
        assert_eq!(out.get_pixel(64, 64), gen.get_pixel(64, 64), "where the letters were, the model's");
        assert!(pattern_share(&orig) > PATTERN_WARN, "a dotted tone is a pattern: {}", pattern_share(&orig));
        assert!(pattern_share(&rgb(128, |x, _| if x % 32 < 2 { [0; 3] } else { [250; 3] })) < 0.1, "paper with a few lines isn't");
        assert!(pattern_share(&rgb(128, |_, _| [250; 3])) == 0.0);
    }

    #[test]
    fn only_a_square_png_is_taken() {
        assert_eq!(square_side(&square_png(64, 64)).unwrap(), 64);
        assert!(square_side(&square_png(64, 65)).unwrap_err().contains("cuadrada"));
        assert!(square_side(b"nope").is_err());
    }

    /// Calls the real model through this module's own request, answer and resize: one paid call. By hand, never in a suite:
    /// GENFILL_KEY_FILE (read, never printed), GENFILL_IN (a square PNG), GENFILL_OUT (the result).
    #[tokio::test]
    #[ignore = "a paid call to the real model"]
    async fn one_real_generation() {
        let key = std::fs::read_to_string(std::env::var("GENFILL_KEY_FILE").unwrap()).unwrap();
        let png = std::fs::read(std::env::var("GENFILL_IN").unwrap()).unwrap();
        let orig = image::load_from_memory(&png).unwrap().to_rgb8();
        let prompt = prompt_for(&std::env::var("GENFILL_PROMPT").unwrap_or_default(), is_gray(&orig));
        let side = square_side(&png).unwrap();
        let (_, res, _) = resolution_for(side).unwrap();
        let (status, body) = call_model(key.trim(), &request_body(&prompt, &png, res)).await.unwrap();
        println!("side {side}, resolution {res}, status {status}, body {} bytes", body.len());
        let Reply::Image { bytes, usd } = read_reply(status, &body) else {
            panic!("no image: status {status}, {}", String::from_utf8_lossy(&body[..body.len().min(400)]));
        };
        let raw = image::load_from_memory(&bytes).unwrap();
        println!("the model's picture: {} x {}, usage.cost {usd:?}", raw.width(), raw.height());
        let out = png_of(&fit(&bytes, &orig).unwrap()).unwrap();
        assert_eq!(square_side(&out).unwrap(), side);
        std::fs::write(std::env::var("GENFILL_OUT").unwrap(), &out).unwrap();
    }
}
