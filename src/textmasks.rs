//! A page's text masks (the app's native/app/src/masks.rs): polygons fixed to the page, in its px, that its texts show
//! through. Positive: a text shows only inside; negative: it's hidden inside. A mask names the texts it takes (their
//! layers, `lang_es/fragment_3_1`); none named: every text of the page. Kept beside the PSD
//! (`.capikoma/masks/<ch>/<pg>.json`, the whole list) by the `masks` live op (layer `masks/page`, the last one wins); the
//! page's session lays them on the texts as unlinked vector masks (page.py `apply_masks`), so the PSD, the server's
//! render and Photoshop have them.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::library::Page;

/// The op's layer and kind.
pub const LAYER: &str = "masks/page";
pub const KIND: &str = "masks";
/// A page's masks at most, and a mask's points at most.
pub const MOST: usize = 64;
pub const MOST_POINTS: usize = 400;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub id: String,
    pub name: String,
    /// `positive` or `negative`.
    #[serde(default = "positive")]
    pub kind: String,
    #[serde(default = "yes")]
    pub shown: bool,
    /// Its corners in the page's px, in order (3 at least).
    pub points: Vec<[f64; 2]>,
    /// The texts it takes; none: every text of the page.
    #[serde(default)]
    pub texts: Vec<String>,
}

fn positive() -> String {
    "positive".into()
}

fn yes() -> bool {
    true
}

/// A list as an op or an agent says it, checked. -> the list, or why not (in English: agents read it).
pub fn check(v: &Value) -> Result<Vec<Mask>, String> {
    let list: Vec<Mask> = serde_json::from_value(v.clone()).map_err(|e| format!("a masks list is [{{id, name, kind: positive|negative, shown?, points: [[x, y], ...], texts?: [layer, ...]}}]: {e}"))?;
    if list.len() > MOST {
        return Err(format!("at most {MOST} masks on a page"));
    }
    let mut ids = std::collections::HashSet::new();
    for m in &list {
        if m.id.trim().is_empty() || !ids.insert(m.id.as_str()) {
            return Err(format!("each mask has an id of its own ({:?})", m.id));
        }
        if m.name.trim().is_empty() || m.name.chars().count() > 60 {
            return Err(format!("mask {}: a name of 1 to 60 characters", m.id));
        }
        if m.kind != "positive" && m.kind != "negative" {
            return Err(format!("mask {}: kind is positive (the text shows only inside) or negative (hidden inside)", m.id));
        }
        if m.points.len() < 3 || m.points.len() > MOST_POINTS {
            return Err(format!("mask {}: 3 to {MOST_POINTS} points", m.id));
        }
        if m.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("mask {}: its points are numbers", m.id));
        }
        if m.texts.iter().any(|t| !t.starts_with("lang_") || !t.contains('/')) {
            return Err(format!("mask {}: its texts are text layers, lang_<xx>/<name>", m.id));
        }
    }
    Ok(list)
}

pub fn path(page: &Page) -> std::path::PathBuf {
    page.dir.join(".capikoma").join("masks").join(&page.chapter).join(format!("{}.json", page.page))
}

/// The page's masks (none: an empty list).
pub fn load(page: &Page) -> Vec<Mask> {
    std::fs::read(path(page)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn save(page: &Page, list: &[Mask]) -> anyhow::Result<()> {
    let p = path(page);
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    crate::store::write_atomic(&p, &serde_json::to_vec(list)?)
}

/// The op that says the page's whole list.
pub fn op(list: &[Mask]) -> Value {
    json!({"layer": LAYER, "kind": KIND, "data": {"list": list}})
}

/// A new id for a mask of `list`.
pub fn free_id(list: &[Mask]) -> String {
    let salt = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    (0..).map(|n| format!("m{salt:x}{n}")).find(|id| !list.iter().any(|m| &m.id == id)).unwrap_or_default()
}

/// A name no mask of `list` has: «Máscara 3».
pub fn free_name(list: &[Mask]) -> String {
    (1..).map(|n| format!("Máscara {n}")).find(|n| !list.iter().any(|m| &m.name == n)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_checked() {
        let ok = json!([{"id": "a", "name": "Ventana", "kind": "positive", "points": [[0, 0], [10, 0], [10, 10]]}]);
        let l = check(&ok).unwrap();
        assert!(l[0].shown && l[0].texts.is_empty(), "shown and on every text when not said");
        for (bad, why) in [
            (json!([{"id": "a", "name": "x", "kind": "positive", "points": [[0, 0], [1, 1]]}]), "3 to"),
            (json!([{"id": "a", "name": "x", "kind": "sideways", "points": [[0, 0], [1, 1], [2, 0]]}]), "kind is"),
            (json!([{"id": "a", "name": "", "kind": "negative", "points": [[0, 0], [1, 1], [2, 0]]}]), "a name"),
            (json!([{"id": "a", "name": "x", "points": [[0, 0], [1, 1], [2, 0]]}, {"id": "a", "name": "y", "points": [[0, 0], [1, 1], [2, 0]]}]), "id of its own"),
            (json!([{"id": "a", "name": "x", "points": [[0, 0], [1, 1], [2, 0]], "texts": ["clean/fragment_1_1"]}]), "text layers"),
            (json!({"id": "a"}), "a masks list"),
        ] {
            let e = check(&bad).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }
}
