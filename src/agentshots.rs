//! What an outside agent saw and what it changed, for the people watching it in the Agente tab: the picture each of
//! its looking calls got (view, compare, erase_preview, font_samples), and the area each change touched before and
//! after the job. Small JPEGs kept a short while in memory, keyed by the call's event id; the browser gets them with
//! its own session (the agent's token never leaves the server).

use crate::library::Page;
use anyhow::Result;
use image::{imageops::FilterType, DynamicImage};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// The longest side of a kept picture (the tab shows it small; the overlay at most this).
pub const SIDE: u32 = 720;
const QUALITY: u8 = 72;
const TTL_MS: u64 = 30 * 60_000;
const MAX_BYTES: usize = 24 << 20;
const MAX_SHOTS: usize = 400;

/// What a call gives the watcher: the picture the agent got, or a before and after of the area it changes in a view.
#[derive(Debug, PartialEq)]
pub enum Plan {
    None,
    Seen,
    Change(String),
}

// tools that only look or measure (agent.py READ_TOOLS), and the ones whose change shows on the clean view
const READ_TOOLS: [&str; 10] = ["look", "list_texts", "list_cleans", "find_fonts", "match_font", "find_balloon", "erase_preview", "compare", "resolve", "ai_mask"];
const CLEAN_TOOLS: [&str; 6] = ["bubble_clean", "erase", "clean_zone", "remove_clean", "redo_clean", "ai_remove"];
const CLEAN_OPS: [&str; 5] = ["clean", "erase", "bubble_clean", "clean_fragment", "reclean"];
// edit ops that change nothing on a view
const QUIET_OPS: [&str; 5] = ["rename", "visible", "check", "ai_review", "highlights"];

/// What the call of `method` `path` (under /agent/v1) with this JSON body gives the watcher. A change is shown on
/// the clean view when it only cleans, else on the language of its texts (the work's base one, `base()`, when it
/// names none).
pub fn plan(method: &str, path: &str, body: &Value, base: impl Fn() -> String) -> Plan {
    let lang_of = |v: &Value| -> Option<String> {
        v["lang"].as_str().map(str::to_string).or_else(|| v["group"].as_str().and_then(|g| g.strip_prefix("lang_")).map(str::to_string))
    };
    match (method, path) {
        // (a measure's picture, the AI mask the agent made or checked among them, is seen when the agent fetches it:
        // the person sees what Manga LaMa will take before it runs)
        ("GET", "/view" | "/compare" | "/picture") => Plan::Seen,
        ("POST", "/tools") => {
            let calls: Vec<&Value> = body["calls"].as_array().into_iter().flatten().filter(|c| !READ_TOOLS.contains(&c["name"].as_str().unwrap_or(""))).collect();
            if calls.is_empty() {
                return Plan::None;
            }
            match calls.iter().find(|c| !CLEAN_TOOLS.contains(&c["name"].as_str().unwrap_or(""))) {
                None => Plan::Change("clean".into()),
                Some(c) => Plan::Change(lang_of(&c["input"]).unwrap_or_else(&base)),
            }
        }
        ("POST", "/edit") => {
            let ops: Vec<&Value> = body["ops"].as_array().into_iter().flatten().filter(|o| !QUIET_OPS.contains(&o["op"].as_str().unwrap_or(""))).collect();
            if ops.is_empty() {
                return Plan::None;
            }
            let text = ops.iter().find(|o| !CLEAN_OPS.contains(&o["op"].as_str().unwrap_or("")) && o["group"] != "clean");
            match text {
                None => Plan::Change("clean".into()),
                Some(o) => Plan::Change(lang_of(o).unwrap_or_else(&base)),
            }
        }
        _ => Plan::None,
    }
}

/// A box (raw px, x0 y0 x1 y1) with room around it to see what it sits in, inside a page of `w` x `h`.
pub fn pad(b: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    let (bw, bh) = ((b[2] - b[0]).abs(), (b[3] - b[1]).abs());
    let m = (bw.max(bh) * 0.15).max(24.0);
    let (x0, x1) = (b[0].min(b[2]), b[0].max(b[2]));
    let (y0, y1) = (b[1].min(b[3]), b[1].max(b[3]));
    [(x0 - m).max(0.0), (y0 - m).max(0.0), (x1 + m).min(w), (y1 + m).min(h)]
}

/// A picture made small for the watcher: at most SIDE on its longest side, as JPEG.
pub fn small(img: &DynamicImage) -> Result<Vec<u8>> {
    let img = if img.width().max(img.height()) > SIDE { img.resize(SIDE, SIDE, FilterType::Triangle) } else { img.clone() };
    crate::images::jpeg(&img, QUALITY)
}

/// The picture of a call's answer (a JPEG, or JSON with a base64 `result.image`) made small.
pub fn of_answer(bytes: &[u8], json: bool) -> Result<Vec<u8>> {
    let img = if json {
        use base64::Engine;
        let v: Value = serde_json::from_slice(bytes)?;
        let b64 = v["result"]["image"].as_str().ok_or_else(|| anyhow::anyhow!("no picture in the answer"))?;
        image::load_from_memory(&base64::engine::general_purpose::STANDARD.decode(b64)?)?
    } else {
        image::load_from_memory(bytes)?
    };
    small(&img)
}

/// The area `b` (raw px, padded) of a view of the page, from its browser preview (small and cached on disk: no
/// full-size view decoded).
pub fn crop(cache: &std::path::Path, page: &Page, view: &str, b: [f64; 4]) -> Result<Vec<u8>> {
    let (rw, rh) = page.raw_size().ok_or_else(|| anyhow::anyhow!("no raw"))?;
    let (bytes, _) = crate::images::preview(cache, page, view, crate::warm::WIDTH)?;
    let img = image::load_from_memory(&bytes)?;
    let [x0, y0, x1, y1] = pad(b, rw as f64, rh as f64);
    let k = img.width() as f64 / rw.max(1) as f64;
    let (a, c) = ((x0 * k) as u32, (y0 * k) as u32);
    let (w, h) = (((x1 * k) as u32).min(img.width()).saturating_sub(a), ((y1 * k) as u32).min(img.height()).saturating_sub(c));
    anyhow::ensure!(w > 4 && h > 4, "the box is empty or outside the page");
    small(&img.crop_imm(a, c, w, h))
}

struct Shot {
    id: u64,
    which: &'static str,
    key: String,
    at: u64,
    img: Arc<Vec<u8>>,
}

/// The kept pictures, oldest first, within an age, a count and a size.
#[derive(Default)]
pub struct Shots {
    list: Mutex<VecDeque<Shot>>,
}

impl Shots {
    /// Keeps the picture `which` (img, before, after) of the call `id` on the page `key`.
    pub fn put(&self, id: u64, which: &'static str, key: &str, img: Vec<u8>, now: u64) {
        let mut l = self.list.lock().unwrap();
        l.push_back(Shot { id, which, key: key.to_string(), at: now, img: Arc::new(img) });
        let mut total: usize = l.iter().map(|s| s.img.len()).sum();
        while l.front().is_some_and(|s| now.saturating_sub(s.at) > TTL_MS || total > MAX_BYTES || l.len() > MAX_SHOTS) {
            total -= l.pop_front().map_or(0, |s| s.img.len());
        }
    }

    /// The picture `which` of the call `id`, and the page it is of.
    pub fn get(&self, id: u64, which: &str, now: u64) -> Option<(String, Arc<Vec<u8>>)> {
        let l = self.list.lock().unwrap();
        l.iter().find(|s| s.id == id && s.which == which && now.saturating_sub(s.at) <= TTL_MS).map(|s| (s.key.clone(), s.img.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_each_call_gives_the_watcher() {
        assert_eq!(plan("GET", "/view", &Value::Null, || "es".into()), Plan::Seen);
        assert_eq!(plan("GET", "/compare", &Value::Null, || "es".into()), Plan::Seen);
        assert_eq!(plan("GET", "/picture", &Value::Null, || "es".into()), Plan::Seen);
        assert_eq!(plan("POST", "/measure", &json!({"name": "ai_mask", "args": {"n": 3}}), || "es".into()), Plan::None);
        assert_eq!(plan("POST", "/measure", &json!({"name": "detect"}), || "es".into()), Plan::None);
        assert_eq!(plan("GET", "/page", &Value::Null, || "es".into()), Plan::None);
        // looking tools only: nothing changes
        assert_eq!(plan("POST", "/tools", &json!({"calls": [{"name": "list_texts"}]}), || "es".into()), Plan::None);
        // cleaning: on the clean view; a text among them: on its language, else the base one
        assert_eq!(plan("POST", "/tools", &json!({"calls": [{"name": "bubble_clean", "input": {"box": [1, 2, 3, 4]}}]}), || "es".into()), Plan::Change("clean".into()));
        assert_eq!(plan("POST", "/tools", &json!({"calls": [{"name": "erase"}, {"name": "add_text", "input": {"lang": "en"}}]}), || "es".into()), Plan::Change("en".into()));
        assert_eq!(plan("POST", "/tools", &json!({"calls": [{"name": "edit_text", "input": {}}]}), || "pt".into()), Plan::Change("pt".into()));
        assert_eq!(plan("POST", "/edit", &json!({"ops": [{"op": "erase"}]}), || "es".into()), Plan::Change("clean".into()));
        assert_eq!(plan("POST", "/edit", &json!({"ops": [{"op": "fade", "group": "lang_en"}]}), || "es".into()), Plan::Change("en".into()));
        assert_eq!(plan("POST", "/edit", &json!({"ops": [{"op": "delete", "group": "clean"}]}), || "es".into()), Plan::Change("clean".into()));
        assert_eq!(plan("POST", "/edit", &json!({"ops": [{"op": "rename"}]}), || "es".into()), Plan::None);
    }

    #[test]
    fn the_box_gets_room_inside_the_page() {
        assert_eq!(pad([100.0, 100.0, 200.0, 140.0], 1000.0, 1000.0), [76.0, 76.0, 224.0, 164.0]);
        assert_eq!(pad([10.0, 0.0, 990.0, 50.0], 1000.0, 1000.0), [0.0, 0.0, 1000.0, 197.0]);
        // (given backwards: the same box)
        assert_eq!(pad([200.0, 140.0, 100.0, 100.0], 1000.0, 1000.0), [76.0, 76.0, 224.0, 164.0]);
    }

    #[test]
    fn pictures_are_small_and_kept_within_the_caps() {
        let big = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2000, 1000, image::Rgb([200, 30, 30])));
        let j = small(&big).unwrap();
        let back = image::load_from_memory(&j).unwrap();
        assert_eq!((back.width(), back.height()), (SIDE, SIDE / 2));

        let s = Shots::default();
        s.put(1, "img", "a/c/p", vec![0; 10], 1000);
        s.put(2, "before", "a/c/p", vec![0; 10], 1000);
        assert_eq!(s.get(1, "img", 2000).unwrap().0, "a/c/p");
        assert!(s.get(1, "before", 2000).is_none());
        assert!(s.get(1, "img", 1000 + TTL_MS + 1).is_none());
        // the oldest go first past the count
        for i in 0..MAX_SHOTS as u64 {
            s.put(10 + i, "img", "a/c/p", vec![0; 10], 3000);
        }
        assert!(s.get(1, "img", 3000).is_none());
        assert!(s.get(10, "img", 3000).is_some());
        // and past the size
        s.put(9999, "img", "a/c/p", vec![0; MAX_BYTES], 3000);
        assert!(s.get(10, "img", 3000).is_none());
        assert!(s.get(9999, "img", 3000).is_some());
    }

    #[test]
    fn a_json_answer_gives_its_picture() {
        use base64::Engine;
        let img = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(40, 30, image::Rgb([0, 0, 0])));
        let b64 = base64::engine::general_purpose::STANDARD.encode(crate::images::jpeg(&img, 80).unwrap());
        let body = serde_json::to_vec(&json!({"result": {"image": b64, "text": "x"}})).unwrap();
        let out = image::load_from_memory(&of_answer(&body, true).unwrap()).unwrap();
        assert_eq!((out.width(), out.height()), (40, 30));
        assert!(of_answer(br#"{"result": {"text": "no"}}"#, true).is_err());
    }
}
