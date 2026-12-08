//! The trash, for an operator: what's in it older than some days with its size, and emptied only when they confirm.
//! Nothing empties it by itself (the owner decides). `capikoma --trash <config> [--days N] [--empty]`.
//!
//! What it holds: removed works (`<library>/.trash/<work>-<ms>/`) and removed chapters and pages
//! (`<work>/.capikoma/trash/<ms>/`, archived works' too). None of it is in the bucket: a work or chapter goes to the
//! trash with every file back on disk (organize.rs `back`), and the bucket's pass deletes their copies as for any file
//! gone from the disk, with its safety check (bucket.rs).

use anyhow::{bail, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Item {
    pub path: PathBuf,
    /// What it was: `obra w` or `w: capítulos o páginas`.
    pub what: String,
    /// When it went to the trash (ms).
    pub at: u64,
    pub files: usize,
    pub bytes: u64,
}

fn size(p: &Path) -> (usize, u64) {
    let (mut n, mut b) = (0, 0);
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(e.path());
            } else if let Ok(m) = e.metadata() {
                n += 1;
                b += m.len();
            }
        }
    }
    (n, b)
}

/// Everything in the trash that went there `days` or more before `now`, oldest first.
pub fn list(root: &Path, days: u64, now: u64) -> Vec<Item> {
    let mut out = vec![];
    let mut add = |path: PathBuf, what: String, at: u64| {
        if now.saturating_sub(at) >= days * 86_400_000 {
            let (files, bytes) = size(&path);
            out.push(Item { path, what, at, files, bytes });
        }
    };
    // (removed works: <work>-<ms>)
    if let Ok(rd) = std::fs::read_dir(root.join(".trash")) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some((work, ms)) = name.rsplit_once('-').and_then(|(w, ms)| Some((w.to_string(), ms.parse().ok()?))) {
                add(e.path(), format!("obra {work}"), ms);
            }
        }
    }
    // (removed chapters and pages, in each work and each archived one)
    let mut works = vec![];
    for dir in [root.to_path_buf(), root.join("_archived")] {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if !name.starts_with(['.', '_']) && e.path().is_dir() {
                    works.push((name, e.path()));
                }
            }
        }
    }
    for (work, dir) in works {
        let Ok(rd) = std::fs::read_dir(dir.join(".capikoma").join("trash")) else { continue };
        for e in rd.flatten() {
            if let Ok(ms) = e.file_name().to_string_lossy().parse() {
                add(e.path(), format!("{work}: capítulos o páginas"), ms);
            }
        }
    }
    out.sort_by_key(|i| i.at);
    out
}

/// These items removed for good: (files, bytes). Only paths inside the library's trash folders are touched.
pub fn empty(root: &Path, items: &[Item]) -> Result<(usize, u64)> {
    let (mut n, mut b) = (0, 0);
    for i in items {
        let rel = i.path.strip_prefix(root)?;
        let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
        let in_trash = matches!(parts.as_slice(), [t, _] if t == ".trash")
            || matches!(parts.as_slice(), [_, c, t, _] if c == ".capikoma" && t == "trash")
            || matches!(parts.as_slice(), [a, _, c, t, _] if a == "_archived" && c == ".capikoma" && t == "trash");
        if !in_trash {
            bail!("not in the trash: {}", i.path.display());
        }
        std::fs::remove_dir_all(&i.path)?;
        n += i.files;
        b += i.bytes;
    }
    Ok((n, b))
}

fn human(b: u64) -> String {
    match b {
        b if b >= 1_000_000_000 => format!("{:.1} GB", b as f64 / 1e9),
        b if b >= 1_000_000 => format!("{:.1} MB", b as f64 / 1e6),
        b => format!("{} KB", b.div_ceil(1000)),
    }
}

/// The command: the list; with `--empty`, emptied after the operator types `vaciar`.
pub fn command(root: &Path, args: &[String]) -> Result<()> {
    let days = args.iter().position(|a| a == "--days").and_then(|i| args.get(i + 1)).map(|d| d.parse()).transpose()?.unwrap_or(30u64);
    let items = list(root, days, crate::store::now_ms());
    let now = crate::store::now_ms();
    for i in &items {
        println!("{:>4} días  {:>9}  {:>6} archivos  {}  ({})", now.saturating_sub(i.at) / 86_400_000, human(i.bytes), i.files, i.what, i.path.display());
    }
    let (files, bytes) = items.iter().fold((0, 0), |(n, b), i| (n + i.files, b + i.bytes));
    println!("En la papelera hace {days} días o más: {} elementos, {files} archivos, {}", items.len(), human(bytes));
    if !args.iter().any(|a| a == "--empty") || items.is_empty() {
        return Ok(());
    }
    println!("Se borrarán para siempre. Escribe vaciar para confirmar:");
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    if line.trim() != "vaciar" {
        println!("No se borró nada.");
        return Ok(());
    }
    let (n, b) = empty(root, &items)?;
    println!("Borrados {n} archivos, {}.", human(b));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_by_age_and_empties_only_the_trash() {
        let root = std::env::temp_dir().join(format!("capikoma-trash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let day = 86_400_000;
        let now = 100 * day;
        for (f, n) in [
            (format!(".trash/w-{}/raw/c1/p.png", 10 * day), 1000),
            (format!(".trash/x-y-{}/rules.yaml", 95 * day), 10),
            (format!("w/.capikoma/trash/{}/raw/c2/p.png", 50 * day), 300),
            (format!("_archived/z/.capikoma/trash/{}/pages/c1/p.psd", 20 * day), 7),
            ("w/raw/c1/p.png".to_string(), 5),
        ] {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, vec![0u8; n]).unwrap();
        }
        let all = list(&root, 0, now);
        assert_eq!(all.iter().map(|i| (i.what.as_str(), i.files, i.bytes)).collect::<Vec<_>>(), vec![
            ("obra w", 1, 1000),
            ("z: capítulos o páginas", 1, 7),
            ("w: capítulos o páginas", 1, 300),
            ("obra x-y", 1, 10),
        ]);
        let old = list(&root, 60, now);
        assert_eq!(old.len(), 2, "only what's 60 days old or more");
        assert_eq!(empty(&root, &old).unwrap(), (2, 1007));
        assert_eq!(list(&root, 0, now).len(), 2);
        assert!(root.join("w/raw/c1/p.png").exists());
        // (a path outside the trash is refused)
        let bad = Item { path: root.join("w/raw"), what: String::new(), at: 0, files: 0, bytes: 0 };
        assert!(empty(&root, &[bad]).is_err());
        assert!(root.join("w/raw/c1/p.png").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
