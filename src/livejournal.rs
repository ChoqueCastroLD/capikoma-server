//! A page's live journal (docs/realtime.md, phase 5): the live ops the server took and told the tabs, on disk before
//! the post is answered, until the page's applier says they are in its session (and so in the op log, which a crash
//! replays from the PSD). A server that stopped finds the ones left here and gives them to the applier again; the op
//! log's `live` ids say which ones made it into the session already, so none goes in twice.

use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

/// One journaled op: its id (unique across server starts), its author and the op.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: u64,
    pub by: String,
    pub op: Value,
}

/// The first id of a server start (`epoch` ms): ids of a later start are always greater.
pub fn first_id(epoch: u64) -> u64 {
    epoch.saturating_mul(1_000_000)
}

/// Appends ops, synced to the disk before it returns.
pub fn append(path: &Path, entries: &[Entry]) -> std::io::Result<()> {
    let mut buf = String::new();
    for e in entries {
        buf.push_str(&json!({"id": e.id, "by": e.by, "op": e.op}).to_string());
        buf.push('\n');
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(buf.as_bytes())?;
    f.sync_data()
}

/// The ops in the journal, oldest first (a line a crash cut short is skipped: its post was never answered).
pub fn read(path: &Path) -> Vec<Entry> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    s.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| Some(Entry { id: v["id"].as_u64()?, by: v["by"].as_str().unwrap_or("").to_string(), op: v["op"].clone() }))
        .collect()
}

/// Drops the ops now in the session (`done`); the file goes when nothing is left.
pub fn drop_done(path: &Path, done: &HashSet<u64>) -> std::io::Result<()> {
    let left: Vec<Entry> = read(path).into_iter().filter(|e| !done.contains(&e.id)).collect();
    if left.is_empty() {
        return match std::fs::remove_file(path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let tmp = path.with_extension("jsonl.tmp");
    let _ = std::fs::remove_file(&tmp);
    append(&tmp, &left)?;
    std::fs::rename(tmp, path)
}

/// The journal ids the op log says are in the session already (its entries' `live`).
pub fn logged_ids(oplog: &Path) -> HashSet<u64> {
    let Ok(s) = std::fs::read_to_string(oplog) else { return HashSet::new() };
    s.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .flat_map(|v| v["live"].as_array().cloned().unwrap_or_default())
        .filter_map(|v| v.as_u64())
        .collect()
}

/// A batch for the applier: the ops in runs of one author each (one history step per run), with their ids.
pub fn batch(entries: &[Entry]) -> Value {
    let mut runs: Vec<Value> = vec![];
    for e in entries {
        match runs.last_mut() {
            Some(r) if r["by"] == e.by.as_str() => {
                r["ops"].as_array_mut().unwrap().push(e.op.clone());
                r["ids"].as_array_mut().unwrap().push(json!(e.id));
            }
            _ => runs.push(json!({"by": e.by, "ops": [e.op], "ids": [e.id]})),
        }
    }
    json!({"runs": runs})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(id: u64, by: &str) -> Entry {
        Entry { id, by: by.into(), op: json!({"layer": "lang_es/f", "kind": "text", "data": {"text": id.to_string()}}) }
    }

    #[test]
    fn what_the_session_has_leaves_the_journal() {
        let d = std::env::temp_dir().join(format!("lj-{}-{}", std::process::id(), first_id(1)));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("p.live.jsonl");
        append(&p, &[e(1, "u:a"), e(2, "u:b")]).unwrap();
        append(&p, &[e(3, "u:b")]).unwrap();
        std::fs::OpenOptions::new().append(true).open(&p).unwrap().write_all(b"{\"id\":4,\"by\"").unwrap();
        assert_eq!(read(&p).iter().map(|x| x.id).collect::<Vec<_>>(), vec![1, 2, 3], "a cut line is not an op");
        drop_done(&p, &[1, 2].into_iter().collect()).unwrap();
        assert_eq!(read(&p), vec![e(3, "u:b")]);
        drop_done(&p, &[3].into_iter().collect()).unwrap();
        assert!(!p.exists(), "nothing left: no file");
        let log = d.join("p.ops.jsonl");
        std::fs::write(&log, "{\"page\":\"o/c/p\",\"ops\":[],\"live\":[7,8]}\n{\"page\":\"o/c/p\",\"ops\":[]}\n").unwrap();
        assert_eq!(logged_ids(&log), [7, 8].into_iter().collect());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_batch_is_runs_of_one_author() {
        let b = batch(&[e(1, "u:a"), e(2, "u:a"), e(3, "u:b"), e(4, "u:a")]);
        let runs = b["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0]["ids"], json!([1, 2]));
        assert_eq!(runs[2]["by"], "u:a");
        assert!(first_id(1_700_000_000_001) > first_id(1_700_000_000_000) + 999_999);
    }
}
