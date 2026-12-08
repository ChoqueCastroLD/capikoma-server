//! Live ops on a page (docs/realtime.md, phase 3): a person's, an agent's or a tool's change as one op
//! `{page, layer: "group/name", kind, data, by, base, op}`, ordered per page (`seq`, the page's version), broadcast to
//! every open tab (`Event::Ops`) and kept in a ring for the tabs that missed some (`GET api/page/ops?since=N`).
//!
//! Versions per layer: an op says the version of its layer its author saw (`base`). Another author's op on that layer
//! since: the op still goes in (the later one wins) and the author of the one it overwrote is told (`overwritten`).
//! A deleted layer takes no more ops (the op is dropped, its author told `dropped`) until it is made again.
//! Ops on different layers never conflict. The page's applier puts them in its session after (jobs.rs `live_run`).

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// The ops kept per page for a tab that missed some (older: it pulls the page by difference, capi-diff.js).
pub const RING: usize = 500;
/// The kinds the server takes (`script`: a page's guion in a language, layer `script/<lang>`, script.rs; `masks`: the page's
/// text masks, layer `masks/page`, textmasks.rs).
pub const KINDS: [&str; 10] = ["create", "delete", "props", "text", "style", "order", "mask", "pixels", "script", "masks"];
/// A pixel or mask op's picture at most (base64 in the op: a brush stroke's rect, a LaMa fill; a page's worth goes as
/// a kit).
pub const PNG_MAX: usize = 16 * 1024 * 1024;
/// A post of ops at most (api/page/ops, agent/v1/ops): a few pixel ops.
pub const POST_MAX: usize = 4 * PNG_MAX;

#[derive(Clone, Debug)]
struct Layer {
    ver: u64,
    by: String,
    op: String,
    deleted: bool,
    at: u64,
    /// Its words, when an op said them.
    words: Option<String>,
    /// An op made it, as a text: where it starts.
    made_text: Option<(f64, f64)>,
    /// An op gave it a box or a shape: its lines wrap by themselves.
    boxed: bool,
    /// How the op that made it says it's laid out: (w, h, letter size, widest line, lines).
    made_set: Option<MadeSet>,
}

/// A new text's layout as its `create` says it, until the PSD's next save measures it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MadeSet {
    pub w: f64,
    pub h: f64,
    pub size: f64,
    pub widest: usize,
    pub lines: usize,
}

fn made_set(d: &Value) -> Option<MadeSet> {
    let (b, words) = (d["box"].as_array()?, d["text"].as_str()?);
    let (w, h) = (b.get(2)?.as_f64()?, b.get(3)?.as_f64()?);
    let widest = words.split('\n').map(|l| l.chars().count()).max()?;
    (w > 0.0 && h > 0.0 && widest > 0).then(|| MadeSet { w, h, size: d["size"].as_f64().unwrap_or(0.0), widest, lines: words.split('\n').count() })
}

/// A layer as the page's ops left it, for what can't wait for the PSD's next save (script.rs `texts_now`).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerNow {
    pub path: String,
    pub deleted: bool,
    /// When its last op came (ms).
    pub at: u64,
    pub words: Option<String>,
    pub made_text: bool,
    pub boxed: bool,
    pub made_set: Option<MadeSet>,
    pub top: f64,
    pub left: f64,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

#[derive(Default)]
struct PageOps {
    seq: u64,
    layers: HashMap<String, Layer>,
    /// Paths a rename left, with when: the PSD's list may still say them.
    moved: HashMap<String, u64>,
    ring: VecDeque<Value>,
}

/// What a post did: the ops that went in (each with its `ver`, the page's version after it) and the notices.
#[derive(Debug, Default)]
pub struct Taken {
    pub seq: u64,
    pub ops: Vec<Value>,
    pub notices: Vec<Value>,
}

pub struct LiveOps {
    pages: Mutex<HashMap<String, PageOps>>,
    /// When this server started (ms): a tab that saw another epoch's versions pulls the page again.
    pub epoch: u64,
}

/// The author of an op id (`u:luis#tab.12` -> `u:luis#tab`): one tab's ops never overwrite each other.
fn author(op: &str) -> &str {
    op.rsplit_once('.').map(|(a, _)| a).unwrap_or(op)
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map(|(p, _)| p).unwrap_or("")
}

/// An op as it came, checked: `layer` and `kind` known, `data` an object. -> the op the server keeps, or why not.
/// `n`: the name an op without its own id gets (`<by>#srv<n>`).
pub fn check(o: &Value, page: &str, by: &str, n: &str) -> Result<Value, String> {
    let layer = o["layer"].as_str().map(str::trim).unwrap_or("");
    // (a name may hold dots, as a text named by its words does: "Entonces él se alejó..."; a part of the path may not
    // be empty or only dots)
    if layer.split('/').any(|s| s.trim().is_empty() || s.chars().all(|c| c == '.')) {
        return Err("an op needs its layer as group/name".into());
    }
    let kind = o["kind"].as_str().unwrap_or("");
    if !KINDS.contains(&kind) {
        return Err(format!("kind {kind:?} is not taken here (taken: {})", KINDS.join(", ")));
    }
    let data = if o["data"].is_null() { json!({}) } else { o["data"].clone() };
    if !data.is_object() {
        return Err("an op's data is an object".into());
    }
    let picture = |d: &Value| -> Result<(), String> {
        let png = d["png"].as_str().unwrap_or("");
        if png.is_empty() || png.len() > PNG_MAX {
            return Err(format!("a picture op carries its png (base64, at most {} MB)", PNG_MAX >> 20));
        }
        if !d["x"].is_null() && !d["x"].is_number() || !d["y"].is_null() && !d["y"].is_number() {
            return Err("a picture op's x and y are numbers".into());
        }
        if !d["mode"].is_null() && d["mode"] != "replace" && d["mode"] != "over" {
            return Err("a picture op's mode is replace or over".into());
        }
        Ok(())
    };
    if kind == "mask" && !(data["reveal"] == true || data["hide"] == true || data["delete"] == true) {
        picture(&data).map_err(|e| format!("a mask op is reveal, hide, delete or a picture: {e}"))?;
    }
    if kind == "pixels" {
        picture(&data)?;
    }
    if kind == crate::textmasks::KIND {
        if layer != crate::textmasks::LAYER {
            return Err(format!("a masks op's layer is {}", crate::textmasks::LAYER));
        }
        crate::textmasks::check(&data["list"])?;
    }
    if kind == "props" {
        if let Some(name) = data.get("name") {
            if !name.as_str().is_some_and(|s| !s.is_empty() && !s.contains('/')) {
                return Err("a layer's name has no slash".into());
            }
        }
    }
    let op = o["op"].as_str().filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("{by}#srv{n}"));
    let mut out = json!({"page": page, "layer": layer, "kind": kind, "data": data, "by": by, "base": o["base"].as_u64().unwrap_or(0), "op": op});
    // (the page's size its numbers are in: docs/realtime.md)
    if o["size"].as_array().is_some_and(|s| s.len() == 2 && s.iter().all(|v| v.as_u64().is_some_and(|n| n > 0))) {
        out["size"] = o["size"].clone();
    }
    Ok(out)
}

/// One op into the page's state: `Some(op with ver)` when it goes in, and the notice it makes (to the author it
/// overwrote, or to its own author when dropped).
fn accept(st: &mut PageOps, mut op: Value) -> (Option<Value>, Option<Value>) {
    let layer = op["layer"].as_str().unwrap_or("").to_string();
    let kind = op["kind"].as_str().unwrap_or("").to_string();
    let id = op["op"].as_str().unwrap_or("").to_string();
    let by = op["by"].as_str().unwrap_or("").to_string();
    let base = op["base"].as_u64().unwrap_or(0);
    let cur = st.layers.get(&layer).cloned();
    let mut notice = None;
    if let Some(c) = &cur {
        if c.deleted && kind != "create" {
            let n = json!({"kind": "dropped", "layer": layer, "to": id, "op": id, "by": c.by, "ver": c.ver});
            return (None, Some(n));
        }
        if !c.deleted && kind != "create" && c.ver != base && author(&c.op) != author(&id) {
            notice = Some(json!({"kind": "overwritten", "layer": layer, "to": c.op, "op": id, "by": by, "ver": st.seq + 1}));
        }
    }
    st.seq += 1;
    let ver = st.seq;
    op["ver"] = json!(ver);
    let d = &op["data"];
    let made = kind == "create" && d["type"] == "text";
    let place = || {
        let (x, y) = if d["box"].is_array() { (d["box"][0].as_f64(), d["box"][1].as_f64()) } else { (d["x"].as_f64(), d["y"].as_f64()) };
        (y.unwrap_or(0.0), x.unwrap_or(0.0))
    };
    let was = cur.as_ref().filter(|c| !c.deleted && kind != "create");
    let words = if made || kind == "text" { d["text"].as_str().map(str::to_string) } else { was.and_then(|c| c.words.clone()) };
    let me = Layer { ver, by, op: id, deleted: kind == "delete", at: now_ms(), words, made_text: if made { Some(place()) } else { was.and_then(|c| c.made_text) }, boxed: !d["point"].is_array() && (d["box"].is_array() || d["area"].is_array() || was.is_some_and(|c| c.boxed)), made_set: if made { made_set(d) } else { was.and_then(|c| c.made_set) } };
    // a rename: the layer goes on under its new path (the old one is free for a new layer)
    if let Some(name) = op["data"]["name"].as_str().filter(|_| kind == "props") {
        let p = parent(&layer);
        let to = if p.is_empty() { name.to_string() } else { format!("{p}/{name}") };
        st.layers.remove(&layer);
        st.moved.insert(layer.clone(), me.at);
        st.moved.remove(&to);
        st.layers.insert(to, me);
    } else {
        // (a group deleted: what was in it goes with it)
        if kind == "delete" {
            let pre = format!("{layer}/");
            for (k, l) in st.layers.iter_mut() {
                if k.starts_with(&pre) {
                    l.deleted = true;
                }
            }
        }
        st.layers.insert(layer, me);
    }
    st.ring.push_back(op.clone());
    while st.ring.len() > RING {
        st.ring.pop_front();
    }
    (Some(op), notice)
}

impl Default for LiveOps {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveOps {
    pub fn new() -> Self {
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
        Self { pages: Mutex::default(), epoch }
    }

    /// Ops of one author for page `key`, in the order they came. Each one checked first: one that is not right
    /// refuses the whole post (nothing goes in).
    pub fn take(&self, key: &str, ops: &[Value], by: &str) -> Result<Taken, String> {
        let mut pages = self.pages.lock().unwrap();
        let st = pages.entry(key.to_string()).or_default();
        // (an op made here is named with this run's epoch: versions start again after a restart, and a tab that saw
        // `srv.5` before it would skip the new `srv.5` as applied)
        let checked = ops
            .iter()
            .enumerate()
            .map(|(i, o)| check(o, key, by, &format!("{}.{}", self.epoch, st.seq + 1 + i as u64)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Taken::default();
        for op in checked {
            let (op, notice) = accept(st, op);
            out.ops.extend(op);
            out.notices.extend(notice);
        }
        out.seq = st.seq;
        Ok(out)
    }

    /// The page's version now, and the layers' (path -> version) that have one.
    pub fn versions(&self, key: &str) -> (u64, Value) {
        let pages = self.pages.lock().unwrap();
        let Some(st) = pages.get(key) else { return (0, json!({})) };
        let v: serde_json::Map<String, Value> = st.layers.iter().filter(|(_, l)| !l.deleted).map(|(k, l)| (k.clone(), json!(l.ver))).collect();
        (st.seq, Value::Object(v))
    }

    /// The page's layers as its ops left them, the paths a rename left as deleted.
    pub fn layers_now(&self, key: &str) -> Vec<LayerNow> {
        let pages = self.pages.lock().unwrap();
        let Some(st) = pages.get(key) else { return vec![] };
        let left = st.moved.iter().map(|(p, at)| LayerNow { path: p.clone(), deleted: true, at: *at, words: None, made_text: false, boxed: false, made_set: None, top: 0.0, left: 0.0 });
        left.chain(st.layers.iter().map(|(p, l)| {
            let (top, x) = l.made_text.unwrap_or((0.0, 0.0));
            LayerNow { path: p.clone(), deleted: l.deleted, at: l.at, words: l.words.clone(), made_text: l.made_text.is_some(), boxed: l.boxed, made_set: l.made_set, top, left: x }
        }))
        .collect()
    }

    /// The ops after version `n`: `None` when some of them left the ring already (the tab pulls the page instead).
    pub fn since(&self, key: &str, n: u64) -> (u64, Option<Vec<Value>>) {
        let pages = self.pages.lock().unwrap();
        let Some(st) = pages.get(key) else { return (0, if n == 0 { Some(vec![]) } else { None }) };
        if n > st.seq {
            return (st.seq, None); // (versions of another epoch)
        }
        let first = st.ring.front().and_then(|o| o["ver"].as_u64()).unwrap_or(st.seq + 1);
        if n + 1 < first {
            return (st.seq, None);
        }
        (st.seq, Some(st.ring.iter().filter(|o| o["ver"].as_u64().unwrap_or(0) > n).cloned().collect()))
    }

    /// The page went (moved, deleted, restored): its versions start again.
    pub fn forget(&self, key: &str) {
        self.pages.lock().unwrap().remove(key);
    }
}

/// A page's layer cache (`.capikoma/cache/layers/<ch>/<pg>.json`, what page.py writes after a change) before and
/// after a tool's step, as ops on its texts: edited, shown or hidden, moved, restyled, deleted, made. The tabs on the
/// page see an agent's text land at once; the exact layer (its font metrics, a new layer's whole style) still comes
/// with the page's change after it (capi-diff.js), which then finds it there already.
pub fn text_ops(before: &Value, after: &Value) -> Vec<Value> {
    let mut out = vec![];
    let groups = |t: &Value| -> Vec<String> {
        t["groups"].as_object().map(|m| m.keys().filter(|g| g.starts_with("lang_")).cloned().collect()).unwrap_or_default()
    };
    let mut gs = groups(after);
    for g in groups(before) {
        if !gs.contains(&g) {
            gs.push(g);
        }
    }
    gs.sort();
    for g in gs {
        let kids = |t: &Value| -> Vec<Value> { t["groups"][&g]["children"].as_array().cloned().unwrap_or_default() };
        let (old, new) = (kids(before), kids(after));
        let find = |list: &[Value], name: &str| list.iter().find(|x| x["name"] == name).cloned();
        let mk = |name: &Value, kind: &str, data: Value| json!({"layer": format!("{g}/{}", name.as_str().unwrap_or("")), "kind": kind, "data": data});
        for o in &old {
            if find(&new, o["name"].as_str().unwrap_or("")).is_none() {
                out.push(mk(&o["name"], "delete", json!({})));
            }
        }
        for n in &new {
            let name = n["name"].as_str().unwrap_or("");
            let Some(o) = find(&old, name) else {
                let mut d = json!({"type": if n["kind"] == "Type" { "text" } else { "pixel" }});
                if n["text"].is_string() {
                    d["text"] = n["text"].clone();
                }
                for (k, v) in [("font", &n["style"]["font"]), ("fontStyle", &n["style"]["fontStyle"]), ("size", &n["style"]["size"]), ("color", &n["style"]["color"])] {
                    if !v.is_null() {
                        d[k] = v.clone();
                    }
                }
                // (its alignment, centre when the page says none: made without it, Capishot set it left, and an agent's
                // balloons showed their lines against the left on every open page, Fire Punch c007 p166 and p170)
                let align = n["style"]["align"].as_str().unwrap_or("center").to_string();
                if n["kind"] == "Type" {
                    d["align"] = json!(align);
                    if let Some(l) = n["style"]["leading"].as_f64() {
                        d["leading"] = json!(l);
                    }
                }
                if let Some(b) = n["bounds"].as_array().filter(|b| b.len() == 4) {
                    // (a point text's x is where its lines line up: the middle of a centred one, the right of one set right)
                    let (x, w) = (b[0].as_f64().unwrap_or(0.0), b[2].as_f64().unwrap_or(0.0));
                    d["x"] = json!(match align.as_str() {
                        "center" => x + w / 2.0,
                        "right" => x + w,
                        _ => x,
                    });
                    // (type.create's y is the first line's baseline, the bounds' its top)
                    d["y"] = json!(b[1].as_f64().unwrap_or(0.0) + 0.8 * n["style"]["size"].as_f64().unwrap_or(0.0));
                }
                out.push(mk(&n["name"], "create", d));
                continue;
            };
            if n["visible"] != o["visible"] && n["visible"].is_boolean() {
                out.push(mk(&n["name"], "props", json!({"visible": n["visible"]})));
            }
            // (a text not known before, null in the old cache, is no change: sending it again re-lays a skewed text,
            // Capishot moves and shrinks it, and Fire Punch c003 p100's BZ went up 141 px with every call of an agent)
            let text_same = n["text"] == o["text"] || !o["text"].is_string();
            if !text_same && n["text"].is_string() {
                out.push(mk(&n["name"], "text", json!({"text": n["text"]})));
            }
            let mut st = serde_json::Map::new();
            for k in ["font", "fontStyle", "size", "color", "fauxBold", "align"] {
                if n["style"][k] != o["style"][k] && !n["style"][k].is_null() {
                    st.insert(k.to_string(), n["style"][k].clone());
                }
            }
            if !st.is_empty() {
                out.push(mk(&n["name"], "style", Value::Object(st)));
            }
            // (turned or leaned by a tool: its whole frame, absolute. Its place alone is the move below)
            let turn = |v: &Value| v["transform"].as_array().filter(|m| m.len() == 6).map(|m| m[..4].iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>());
            if let (Some(a), Some(b)) = (turn(&o), turn(n)) {
                if a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3) {
                    out.push(mk(&n["name"], "props", json!({"transform": n["transform"]})));
                }
            }
            // (bounds change with the text and the style: only a move when both are the same)
            if let (true, true, Some(a), Some(b)) = (text_same, n["style"] == o["style"], o["bounds"].as_array(), n["bounds"].as_array()) {
                let f = |v: &[Value], i: usize| v.get(i).and_then(Value::as_f64).unwrap_or(0.0);
                let (dx, dy) = ((f(b, 0) - f(a, 0)).round(), (f(b, 1) - f(a, 1)).round());
                if (dx != 0.0 || dy != 0.0) && (f(b, 2) - f(a, 2)).abs() < 1.0 && (f(b, 3) - f(a, 3)).abs() < 1.0 {
                    out.push(mk(&n["name"], "props", json!({"dx": dx, "dy": dy})));
                }
            }
        }
    }
    out
}

/// A tool's op (its edit in the session already, jobs.rs `post_job_ops`) as the page's applier takes it again: only
/// what sets a value (a text, a style, shown, opacity), so doing it twice is doing it once. A move is relative (two
/// moves add up in any order: never again), a create or delete is there already. -> None: nothing to do again.
pub fn reapplied(op: &Value) -> Option<Value> {
    let mut op = op.clone();
    match op["kind"].as_str()? {
        "text" | "style" => Some(op),
        "props" => {
            let d = op["data"].as_object_mut()?;
            d.retain(|k, _| ["visible", "opacity", "blend", "locked"].contains(&k.as_str()));
            (!d.is_empty()).then_some(op)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_layers_as_the_ops_left_them() {
        let l = LiveOps::new();
        let op = |layer: &str, kind: &str, data: Value| json!({"layer": layer, "kind": kind, "data": data});
        l.take("p", &[op("lang_es/a", "create", json!({"type": "text", "text": "hola", "box": [10, 20, 5, 5]})), op("lang_es/b", "text", json!({"text": "de antes"})), op("lang_es/c", "delete", json!({})), op("lang_es/a", "text", json!({"text": "adiós"}))], "u:a").unwrap();
        l.take("p", &[op("lang_es/d", "create", json!({"type": "text", "text": "x", "x": 3, "y": 4})), op("lang_es/d", "props", json!({"name": "e"}))], "u:a").unwrap();
        let by = |p: &str| l.layers_now("p").into_iter().find(|x| x.path == p).unwrap();
        let a = by("lang_es/a");
        assert_eq!((a.words.as_deref(), a.made_text, a.top, a.left, a.deleted), (Some("adiós"), true, 20.0, 10.0, false));
        // (a new text told point: as its `create` measured it, what new words in it are fit by)
        l.take("p", &[op("lang_es/f", "create", json!({"type": "text", "text": "UNO\nDOS TRES", "box": [0, 0, 80, 40], "size": 20.0})), op("lang_es/f", "props", json!({"point": [0, 0]}))], "u:a").unwrap();
        let f = by("lang_es/f");
        assert!(!f.boxed);
        assert_eq!(f.made_set, Some(MadeSet { w: 80.0, h: 40.0, size: 20.0, widest: 8, lines: 2 }));
        l.take("p", &[op("lang_es/g", "create", json!({"type": "text", "text": "X", "box": [0, 0, 80, 40]})), op("lang_es/g", "props", json!({"area": [[0, 0], [9, 0], [9, 9]]}))], "u:a").unwrap();
        assert!(by("lang_es/g").boxed, "a shape wraps by itself");
        assert_eq!((by("lang_es/b").words.as_deref(), by("lang_es/b").made_text), (Some("de antes"), false));
        assert!(by("lang_es/c").deleted);
        assert!(by("lang_es/d").deleted, "a rename leaves its old path");
        assert_eq!((by("lang_es/e").words.as_deref(), by("lang_es/e").top), (Some("x"), 4.0));
    }

    use super::*;

    #[test]
    fn a_new_text_comes_with_its_size_and_a_new_size_is_told() {
        let t = |size: f64| json!({"groups": {"lang_es": {"children": [{"name": "fragment_1_1", "kind": "Type", "text": "HOLA", "bounds": [1, 2, 3, 4], "style": {"font": "F", "size": size, "color": "#000000"}}]}}});
        let empty = json!({"groups": {"lang_es": {"children": []}}});
        let made = text_ops(&empty, &t(33.0));
        assert_eq!((made[0]["kind"].as_str(), made[0]["data"]["size"].as_f64()), (Some("create"), Some(33.0)));
        let styled = text_ops(&t(33.0), &t(29.5));
        assert_eq!(styled[0]["kind"], "style");
        assert_eq!(styled[0]["data"]["size"], json!(29.5));
    }

    fn op(layer: &str, kind: &str, base: u64, id: &str) -> Value {
        json!({"layer": layer, "kind": kind, "data": {"text": "x"}, "base": base, "op": id})
    }

    #[test]
    fn an_op_made_here_is_named_apart_from_the_same_version_of_another_run() {
        let (a, mut b) = (LiveOps::new(), LiveOps::new());
        b.epoch = a.epoch + 1;
        let o = json!({"layer": "lang_es/f", "kind": "text", "data": {"text": "v1"}});
        let (x, y) = (a.take("k", &[o.clone()], "agente:t").unwrap(), b.take("k", &[o], "agente:t").unwrap());
        assert_eq!(x.ops[0]["ver"], y.ops[0]["ver"], "versions start again after a restart");
        assert_ne!(x.ops[0]["op"], y.ops[0]["op"], "a tab that applied the first never takes the second for it");
    }

    #[test]
    fn a_tools_op_is_done_again_only_where_it_sets_a_value() {
        let t = json!({"layer": "lang_es/f", "kind": "text", "data": {"text": "v1"}});
        assert_eq!(reapplied(&t), Some(t.clone()), "a text sets the words: again after a live op that came meanwhile");
        let p = reapplied(&json!({"layer": "lang_es/f", "kind": "props", "data": {"visible": false, "dx": 4, "dy": 0}})).unwrap();
        assert_eq!(p["data"], json!({"visible": false}), "a move adds up: never twice");
        assert!(reapplied(&json!({"layer": "lang_es/f", "kind": "props", "data": {"dx": 4}})).is_none());
        assert!(reapplied(&json!({"layer": "lang_es/f", "kind": "create", "data": {"type": "text"}})).is_none());
        assert!(reapplied(&json!({"layer": "lang_es/f", "kind": "delete", "data": {}})).is_none());
    }

    #[test]
    fn a_layer_named_by_its_words_goes_in_a_path_of_dots_does_not() {
        assert!(check(&op("lang_es/Entonces él se alejó...", "create", 0, "u:a#t1.1"), "k", "u:a", "1.1").is_ok());
        for bad in ["", "lang_es/..", "../x", "lang_es/", "/x", "a//b", "lang_es/."] {
            assert!(check(&op(bad, "text", 0, "u:a#t1.1"), "k", "u:a", "1.1").is_err(), "{bad:?}");
        }
    }

    #[test]
    fn ops_on_two_layers_both_go_in() {
        let l = LiveOps::new();
        let a = l.take("o/c/p", &[op("lang_es/fragment_1_1", "text", 0, "u:a#t1.1")], "u:a").unwrap();
        let b = l.take("o/c/p", &[op("lang_es/fragment_2_1", "text", 0, "u:b#t2.1")], "u:b").unwrap();
        assert_eq!((a.seq, b.seq), (1, 2));
        assert!(a.notices.is_empty() && b.notices.is_empty(), "different layers never conflict");
        assert_eq!(b.ops[0]["ver"], 2);
        assert_eq!(l.versions("o/c/p").1["lang_es/fragment_1_1"], 1);
    }

    #[test]
    fn the_later_wins_and_the_one_overwritten_is_told() {
        let l = LiveOps::new();
        l.take("k", &[op("lang_es/f", "text", 0, "u:a#t1.1")], "u:a").unwrap();
        // b saw version 0, a wrote 1 since
        let b = l.take("k", &[op("lang_es/f", "text", 0, "u:b#t2.1")], "u:b").unwrap();
        assert_eq!(b.ops.len(), 1, "still applied");
        assert_eq!(b.notices[0]["kind"], "overwritten");
        assert_eq!(b.notices[0]["to"], "u:a#t1.1");
        assert_eq!(b.notices[0]["by"], "u:b");
        // the same tab twice before it saw its echo: no notice
        let a2 = l.take("k", &[op("lang_es/f", "text", 1, "u:b#t2.2")], "u:b").unwrap();
        assert!(a2.notices.is_empty());
        // having seen version 3: no conflict
        let c = l.take("k", &[op("lang_es/f", "text", 3, "u:c#t3.1")], "u:c").unwrap();
        assert!(c.notices.is_empty());
    }

    #[test]
    fn a_delete_beats_a_later_op_until_made_again() {
        let l = LiveOps::new();
        l.take("k", &[op("lang_es/f", "delete", 0, "u:a#t.1")], "u:a").unwrap();
        let b = l.take("k", &[op("lang_es/f", "text", 0, "u:b#t.1")], "u:b").unwrap();
        assert!(b.ops.is_empty());
        assert_eq!(b.notices[0]["kind"], "dropped");
        assert_eq!(b.notices[0]["to"], "u:b#t.1");
        let c = l.take("k", &[json!({"layer": "lang_es/f", "kind": "create", "data": {"type": "text"}})], "u:c").unwrap();
        assert_eq!(c.ops.len(), 1);
        assert_eq!(l.take("k", &[op("lang_es/f", "text", 2, "u:b#t.2")], "u:b").unwrap().ops.len(), 1);
    }

    #[test]
    fn a_rename_moves_the_version_and_a_wrong_op_refuses_the_post() {
        let l = LiveOps::new();
        l.take("k", &[json!({"layer": "lang_es/a", "kind": "props", "data": {"name": "b"}, "op": "u:a#t.1"})], "u:a").unwrap();
        let v = l.versions("k").1;
        assert_eq!(v["lang_es/b"], 1);
        assert!(v.get("lang_es/a").is_none());
        assert!(l.take("k", &[op("lang_es/x", "text", 0, "u:a#t.2"), json!({"layer": "lang_es/y", "kind": "pixels"})], "u:a").is_err(), "pixels without a png");
        assert_eq!(l.versions("k").0, 1, "nothing of a refused post went in");
        assert!(l.take("k", &[json!({"layer": "", "kind": "text"})], "u:a").is_err());
    }

    #[test]
    fn pixel_and_mask_pictures_are_ops_of_their_layer() {
        let l = LiveOps::new();
        let px = json!({"layer": "clean/fragment_1_1", "kind": "pixels", "data": {"png": "iVBORw0KGgo=", "x": 3, "y": 4, "mode": "replace"}, "op": "u:a#t.1"});
        let b = l.take("k", &[px], "u:a").unwrap();
        assert_eq!(b.ops[0]["data"]["x"], 3);
        assert_eq!(l.versions("k").1["clean/fragment_1_1"], 1);
        let mask = json!({"layer": "clean/fragment_1_1", "kind": "mask", "data": {"png": "iVBORw0KGgo="}, "op": "u:a#t.2"});
        assert!(l.take("k", &[mask], "u:a").is_ok());
        assert!(l.take("k", &[json!({"layer": "clean/f", "kind": "pixels", "data": {"png": "x", "mode": "under"}})], "u:a").is_err());
        assert!(l.take("k", &[json!({"layer": "clean/f", "kind": "mask", "data": {}})], "u:a").is_err());
    }

    #[test]
    fn since_replays_what_the_ring_still_has() {
        let l = LiveOps::new();
        for i in 0..(RING as u64 + 10) {
            l.take("k", &[op(&format!("lang_es/f{}", i % 7), "text", 0, &format!("u:a#t.{i}"))], "u:a").unwrap();
        }
        let (seq, ops) = l.since("k", RING as u64);
        assert_eq!(seq, RING as u64 + 10);
        let ops = ops.unwrap();
        assert_eq!(ops.len(), 10);
        assert_eq!(ops[0]["ver"], RING as u64 + 1, "in order");
        assert!(l.since("k", 3).1.is_none(), "left the ring: the page again");
        assert_eq!(l.since("k", seq).1.unwrap().len(), 0);
        assert!(l.since("k", seq + 5).1.is_none(), "another epoch's version");
        assert_eq!(l.since("other", 0).1.unwrap().len(), 0);
    }

    #[test]
    fn a_tools_texts_become_ops() {
        let t = |kids: Value| json!({"groups": {"lang_es": {"children": kids}, "clean": {"children": []}}});
        let before = t(json!([
            {"name": "fragment_1_1", "kind": "Type", "text": "HOLA", "visible": true, "bounds": [10, 10, 50, 20], "style": {"font": "A"}},
            {"name": "fragment_2_1", "kind": "Type", "text": "ADIOS", "visible": true, "bounds": [10, 40, 50, 20], "style": {"font": "A"}},
            {"name": "fragment_3_1", "kind": "Type", "text": "YA", "visible": true, "bounds": [10, 80, 50, 20], "style": {"font": "A"}}
        ]));
        let after = t(json!([
            {"name": "fragment_1_1", "kind": "Type", "text": "HOLA!", "visible": true, "bounds": [10, 10, 52, 20], "style": {"font": "A"}},
            {"name": "fragment_3_1", "kind": "Type", "text": "YA", "visible": false, "bounds": [15, 82, 50, 20], "style": {"font": "B"}},
            {"name": "fragment_4_1", "kind": "Type", "text": "NUEVO", "visible": true, "bounds": [5, 90, 50, 20], "style": {"font": "A", "color": "#000000"}}
        ]));
        let ops = text_ops(&before, &after);
        let k: Vec<(String, String)> = ops.iter().map(|o| (o["layer"].as_str().unwrap().into(), o["kind"].as_str().unwrap().into())).collect();
        let has = |l: &str, kd: &str| k.contains(&(l.to_string(), kd.to_string()));
        assert!(has("lang_es/fragment_2_1", "delete"));
        assert!(has("lang_es/fragment_1_1", "text"));
        assert!(!has("lang_es/fragment_1_1", "props"), "its bounds changed with its text, not a move");
        assert!(has("lang_es/fragment_3_1", "props") && has("lang_es/fragment_3_1", "style"));
        let mk = ops.iter().find(|o| o["kind"] == "create").unwrap();
        assert_eq!(mk["data"]["text"], "NUEVO");
        // (centred, as the page says none: its x the middle of its bounds, Fire Punch c007's texts made left)
        assert_eq!((mk["data"]["x"].as_f64(), mk["data"]["align"].as_str()), (Some(30.0), Some("center")));
        assert!(text_ops(&after, &after).is_empty());
    }

    #[test]
    fn a_tools_turn_is_told_and_a_move_alone_stays_a_move() {
        let t = |tf: Value, x: i64| json!({"groups": {"lang_es": {"children": [{"name": "fragment_1_1", "kind": "Type", "text": "A", "visible": true, "bounds": [x, 0, 9, 9], "transform": tf, "style": {"font": "A"}}]}}});
        let plain = json!([1, 0, 0, 1, 5, 5]);
        let turned = json!([0.9, 0.4, -0.4, 0.9, 5, 5]);
        let ops = text_ops(&t(plain.clone(), 0), &t(turned.clone(), 0));
        assert_eq!(ops[0]["data"]["transform"], turned);
        let ops = text_ops(&t(plain.clone(), 0), &t(json!([1, 0, 0, 1, 25, 5]), 20));
        assert!(ops.iter().all(|o| o["data"].get("transform").is_none()) && ops[0]["data"]["dx"] == 20.0, "{ops:?}");
    }
}
