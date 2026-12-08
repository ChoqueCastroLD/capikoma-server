//! `.koma`: a work, a chapter or some pages in one file, to keep or pass to someone (no server between them). A ZIP
//! (stored, ZIP64, so a work of tens of GB streams out as it is read) of the work's own files as they are on disk:
//! the PSDs, the raws, the guion, tags, rules and what the tools measured. What is made again from those (renders,
//! caches, history, trash) stays out. Its `koma.json` (the last entry) says what it holds, each file's sha256.
//!
//! Import: a new work, or merged into the same work (same koma id): a file not here is added; the same bytes skipped; a
//! file changed only on the other side (here it is still what the last exchange had) replaced; a page changed on both
//! sides kept both: the incoming one under `.capikoma/koma-conflicts/<from>/`, said in the answer.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const MANIFEST: &str = "koma.json";
/// What a work keeps of its exchanges: its koma id and each file's sha256 as last exported or imported.
const STATE: &str = ".capikoma/koma.json";
const CONFLICTS: &str = ".capikoma/koma-conflicts";
/// `.capikoma` folders made again from the work's own files (or the server's business): left out.
const SKIP_DIRS: [&str; 12] = ["cache", "history", "render", "trash", "work", "publish", "base", "review", "tmp", "koma-conflicts", "legacy-imported", "upscale-tmp"];
const SKIP_FILES: [&str; 5] = ["ai-spend.jsonl", "scan.json", "koma.json", "moved.json", "server.log"];

#[derive(Clone, Debug, PartialEq)]
pub enum Scope {
    Work,
    Chapter(String),
    Pages(String, Vec<String>),
}

impl Scope {
    pub fn json(&self) -> Value {
        match self {
            Scope::Work => json!({"kind": "work"}),
            Scope::Chapter(c) => json!({"kind": "chapter", "chapter": c}),
            Scope::Pages(c, p) => json!({"kind": "pages", "chapter": c, "pages": p}),
        }
    }
}

fn skipped(rel: &str) -> bool {
    let parts: Vec<&str> = rel.split('/').collect();
    let name = parts.last().copied().unwrap_or("");
    if name.ends_with(".lock") || name.ends_with(".tmp") || name.contains(".tmp.") || name.starts_with(".nfs") {
        return true;
    }
    if parts.first() == Some(&".capikoma") {
        if parts.len() == 2 && SKIP_FILES.contains(&name) {
            return true;
        }
        if parts.len() > 2 && SKIP_DIRS.contains(&parts[1]) {
            return true;
        }
        // (trees-*.json and the like: a job's scratch at the top)
        if parts.len() == 2 && (name.starts_with("trees-") || name.ends_with(".bad")) {
            return true;
        }
    }
    false
}

fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(rel) = p.strip_prefix(root) else { continue };
        let rel = rel.to_string_lossy().replace('\\', "/");
        if skipped(&format!("{rel}/x")) && p.is_dir() {
            continue;
        }
        if p.is_dir() {
            walk(&p, root, out);
        } else if !skipped(&rel) {
            out.push(rel);
        }
    }
}

/// The files of `scope` in the work at `dir` (paths relative to it, `/`-separated, sorted).
pub fn files(dir: &Path, scope: &Scope) -> Vec<String> {
    let mut out = vec![];
    match scope {
        Scope::Work => walk(dir, dir, &mut out),
        Scope::Chapter(ch) | Scope::Pages(ch, _) => {
            for f in ["rules.yaml"] {
                if dir.join(f).is_file() {
                    out.push(f.to_string());
                }
            }
            if let Ok(rd) = std::fs::read_dir(dir.join(".capikoma")) {
                for e in rd.flatten() {
                    let rel = format!(".capikoma/{}", e.file_name().to_string_lossy());
                    if e.path().is_file() && !skipped(&rel) {
                        out.push(rel);
                    }
                }
            }
            for d in crate::library::chapter_dirs(dir, ch) {
                walk(&d, dir, &mut out);
            }
            if let Scope::Pages(_, pages) = scope {
                let chs = format!("/{ch}/");
                out.retain(|f| {
                    if !f.contains(&chs) && !f.starts_with(&format!("{ch}/")) {
                        return true; // (the work's own files, not a chapter's)
                    }
                    let name = f.rsplit('/').next().unwrap_or("");
                    pages.iter().any(|p| name.starts_with(p.as_str()))
                });
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

// ---------------------------------------------------------------- ZIP (stored, ZIP64), written as it streams

struct Entry {
    name: String,
    crc: u32,
    size: u64,
    offset: u64,
}

pub struct ZipOut<W: Write> {
    w: W,
    at: u64,
    entries: Vec<Entry>,
}

const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = (2020 - 1980) << 9 | 1 << 5 | 1;

impl<W: Write> ZipOut<W> {
    pub fn new(w: W) -> Self {
        ZipOut { w, at: 0, entries: vec![] }
    }

    fn put(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b)?;
        self.at += b.len() as u64;
        Ok(())
    }

    /// One entry from `r`, read to its end. -> (size, crc, sha256 hex).
    pub fn entry(&mut self, name: &str, r: &mut dyn Read) -> Result<(u64, u32, String)> {
        let offset = self.at;
        let n = name.as_bytes();
        let mut h = Vec::with_capacity(30 + n.len() + 20);
        h.extend(0x04034b50u32.to_le_bytes());
        h.extend(45u16.to_le_bytes());
        h.extend(0x0808u16.to_le_bytes()); // (sizes after the data; names in UTF-8)
        h.extend(0u16.to_le_bytes()); // stored
        h.extend(DOS_TIME.to_le_bytes());
        h.extend(DOS_DATE.to_le_bytes());
        h.extend(0u32.to_le_bytes());
        h.extend(u32::MAX.to_le_bytes());
        h.extend(u32::MAX.to_le_bytes());
        h.extend((n.len() as u16).to_le_bytes());
        h.extend(20u16.to_le_bytes());
        h.extend(n);
        h.extend(1u16.to_le_bytes());
        h.extend(16u16.to_le_bytes());
        h.extend(0u64.to_le_bytes());
        h.extend(0u64.to_le_bytes());
        self.put(&h)?;
        let mut crc = crc32fast::Hasher::new();
        let mut sha = Sha256::new();
        let mut size = 0u64;
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let k = r.read(&mut buf)?;
            if k == 0 {
                break;
            }
            crc.update(&buf[..k]);
            sha.update(&buf[..k]);
            self.put(&buf[..k])?;
            size += k as u64;
        }
        let crc = crc.finalize();
        let mut d = Vec::with_capacity(24);
        d.extend(0x08074b50u32.to_le_bytes());
        d.extend(crc.to_le_bytes());
        d.extend(size.to_le_bytes());
        d.extend(size.to_le_bytes());
        self.put(&d)?;
        self.entries.push(Entry { name: name.to_string(), crc, size, offset });
        Ok((size, crc, hex(&sha.finalize())))
    }

    pub fn finish(mut self) -> Result<W> {
        let cd_at = self.at;
        let entries = std::mem::take(&mut self.entries);
        for e in &entries {
            let n = e.name.as_bytes();
            let mut c = Vec::with_capacity(46 + n.len() + 28);
            c.extend(0x02014b50u32.to_le_bytes());
            c.extend((45u16 | 3 << 8).to_le_bytes());
            c.extend(45u16.to_le_bytes());
            c.extend(0x0808u16.to_le_bytes());
            c.extend(0u16.to_le_bytes());
            c.extend(DOS_TIME.to_le_bytes());
            c.extend(DOS_DATE.to_le_bytes());
            c.extend(e.crc.to_le_bytes());
            c.extend(u32::MAX.to_le_bytes());
            c.extend(u32::MAX.to_le_bytes());
            c.extend((n.len() as u16).to_le_bytes());
            c.extend(28u16.to_le_bytes());
            c.extend(0u16.to_le_bytes());
            c.extend(0u16.to_le_bytes());
            c.extend(0u16.to_le_bytes());
            c.extend((0o100644u32 << 16).to_le_bytes());
            c.extend(u32::MAX.to_le_bytes());
            c.extend(n);
            c.extend(1u16.to_le_bytes());
            c.extend(24u16.to_le_bytes());
            c.extend(e.size.to_le_bytes());
            c.extend(e.size.to_le_bytes());
            c.extend(e.offset.to_le_bytes());
            self.put(&c)?;
        }
        let cd_size = self.at - cd_at;
        let z64_at = self.at;
        let k = entries.len() as u64;
        let mut z = Vec::with_capacity(56 + 20 + 22);
        z.extend(0x06064b50u32.to_le_bytes());
        z.extend(44u64.to_le_bytes());
        z.extend(45u16.to_le_bytes());
        z.extend(45u16.to_le_bytes());
        z.extend(0u32.to_le_bytes());
        z.extend(0u32.to_le_bytes());
        z.extend(k.to_le_bytes());
        z.extend(k.to_le_bytes());
        z.extend(cd_size.to_le_bytes());
        z.extend(cd_at.to_le_bytes());
        z.extend(0x07064b50u32.to_le_bytes());
        z.extend(0u32.to_le_bytes());
        z.extend(z64_at.to_le_bytes());
        z.extend(1u32.to_le_bytes());
        z.extend(0x06054b50u32.to_le_bytes());
        z.extend(0u16.to_le_bytes());
        z.extend(0u16.to_le_bytes());
        z.extend(u16::MAX.to_le_bytes());
        z.extend(u16::MAX.to_le_bytes());
        z.extend(u32::MAX.to_le_bytes());
        z.extend(u32::MAX.to_le_bytes());
        z.extend(0u16.to_le_bytes());
        self.put(&z)?;
        self.w.flush()?;
        Ok(self.w)
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_of(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(hex(&h.finalize()))
}

fn mtime_ms(p: &Path) -> u64 {
    std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64)
}

/// The work's koma state: its id (made once) and the sha256 of each file as the last exchange had it.
fn state(dir: &Path) -> Value {
    let mut v: Value = std::fs::read(dir.join(STATE)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!({}));
    if !v["id"].is_string() {
        let mut b = [0u8; 12];
        getrandom::getrandom(&mut b).ok();
        v["id"] = json!(hex(&b));
    }
    if !v["seen"].is_object() {
        v["seen"] = json!({});
    }
    v
}

fn save_state(dir: &Path, v: &Value) -> Result<()> {
    std::fs::create_dir_all(dir.join(".capikoma"))?;
    crate::store::write_atomic(&dir.join(STATE), serde_json::to_string(v)?.as_bytes())
}

/// Writes the `.koma` of `scope` of the work `slug` at `dir` to `w`, as it reads the files. `by`: who exports (a name).
pub fn export<W: Write>(dir: &Path, slug: &str, name: &str, scope: &Scope, by: &str, app: &str, w: W) -> Result<W> {
    let list = files(dir, scope);
    let mut st = state(dir);
    let mut z = ZipOut::new(w);
    let mut entries = vec![];
    for rel in &list {
        let p = dir.join(rel);
        let Ok(mut f) = std::fs::File::open(&p) else { continue };
        let (size, _, sha) = z.entry(rel, &mut f)?;
        entries.push(json!({"path": rel, "size": size, "sha256": sha, "mtime": mtime_ms(&p)}));
        st["seen"][rel.as_str()] = json!(sha);
    }
    let man = json!({
        "format": "koma", "version": 1, "id": st["id"], "work": {"slug": slug, "name": name},
        "scope": scope.json(), "by": by, "app": app, "made": crate::store::now_ms(), "files": entries,
    });
    let mb = serde_json::to_vec_pretty(&man)?;
    z.entry(MANIFEST, &mut mb.as_slice())?;
    save_state(dir, &st)?;
    z.finish()
}

// ---------------------------------------------------------------- reading

pub struct ZipEntry {
    pub name: String,
    pub method: u16,
    pub csize: u64,
    #[allow(dead_code)]
    pub size: u64,
    pub offset: u64,
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// The entries of the ZIP `f` by its central directory (ZIP64 too).
pub fn read_dir(f: &mut std::fs::File) -> Result<Vec<ZipEntry>> {
    let len = f.seek(SeekFrom::End(0))?;
    let tail = len.min(66_000 + 22);
    f.seek(SeekFrom::Start(len - tail))?;
    let mut t = vec![0u8; tail as usize];
    f.read_exact(&mut t)?;
    let eocd = (0..t.len().saturating_sub(21)).rev().find(|&i| u32_at(&t, i) == 0x06054b50).ok_or_else(|| anyhow!("no es un archivo .koma (zip)"))?;
    let mut count = u16_at(&t, eocd + 10) as u64;
    let mut cd_size = u32_at(&t, eocd + 12) as u64;
    let mut cd_at = u32_at(&t, eocd + 16) as u64;
    if eocd >= 20 && u32_at(&t, eocd - 20) == 0x07064b50 {
        let z_at = u64_at(&t, eocd - 20 + 8);
        f.seek(SeekFrom::Start(z_at))?;
        let mut z = [0u8; 56];
        f.read_exact(&mut z)?;
        if u32_at(&z, 0) == 0x06064b50 {
            count = u64_at(&z, 32);
            cd_size = u64_at(&z, 40);
            cd_at = u64_at(&z, 48);
        }
    }
    f.seek(SeekFrom::Start(cd_at))?;
    let mut cd = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd)?;
    let mut out = Vec::with_capacity(count as usize);
    let mut i = 0;
    while i + 46 <= cd.len() && u32_at(&cd, i) == 0x02014b50 {
        let method = u16_at(&cd, i + 10);
        let mut csize = u32_at(&cd, i + 20) as u64;
        let mut size = u32_at(&cd, i + 24) as u64;
        let nl = u16_at(&cd, i + 28) as usize;
        let xl = u16_at(&cd, i + 30) as usize;
        let cl = u16_at(&cd, i + 32) as usize;
        let mut offset = u32_at(&cd, i + 42) as u64;
        let name = String::from_utf8_lossy(&cd[i + 46..i + 46 + nl]).replace('\\', "/");
        let mut x = i + 46 + nl;
        let xend = x + xl;
        while x + 4 <= xend {
            let id = u16_at(&cd, x);
            let sz = u16_at(&cd, x + 2) as usize;
            if id == 1 {
                let mut k = x + 4;
                if size == u32::MAX as u64 && k + 8 <= x + 4 + sz {
                    size = u64_at(&cd, k);
                    k += 8;
                }
                if csize == u32::MAX as u64 && k + 8 <= x + 4 + sz {
                    csize = u64_at(&cd, k);
                    k += 8;
                }
                if offset == u32::MAX as u64 && k + 8 <= x + 4 + sz {
                    offset = u64_at(&cd, k);
                }
            }
            x += 4 + sz;
        }
        out.push(ZipEntry { name, method, csize, size, offset });
        i = xend + cl;
    }
    Ok(out)
}

/// Entry `e`'s bytes as a reader.
pub fn open_entry<'a>(f: &'a mut std::fs::File, e: &ZipEntry) -> Result<Box<dyn Read + 'a>> {
    f.seek(SeekFrom::Start(e.offset))?;
    let mut h = [0u8; 30];
    f.read_exact(&mut h)?;
    if u32_at(&h, 0) != 0x04034b50 {
        bail!("entrada dañada: {}", e.name);
    }
    let skip = u16_at(&h, 26) as i64 + u16_at(&h, 28) as i64;
    f.seek(SeekFrom::Current(skip))?;
    let lim = f.take(e.csize);
    Ok(match e.method {
        0 => Box::new(lim),
        8 => Box::new(flate2::read::DeflateDecoder::new(lim)),
        m => bail!("compresión {m} no soportada en {}", e.name),
    })
}

pub fn manifest(f: &mut std::fs::File, entries: &[ZipEntry]) -> Result<Value> {
    let e = entries.iter().find(|e| e.name == MANIFEST).ok_or_else(|| anyhow!("no es un archivo .koma: le falta koma.json"))?;
    let mut s = String::new();
    open_entry(f, e)?.read_to_string(&mut s)?;
    let v: Value = serde_json::from_str(&s).context("koma.json")?;
    if v["format"] != "koma" {
        bail!("no es un archivo .koma");
    }
    Ok(v)
}

fn safe(rel: &str) -> bool {
    !rel.is_empty() && !rel.starts_with('/') && !rel.contains('\\') && rel.split('/').all(|s| !s.is_empty() && s != "." && s != "..") && !rel.contains(':')
}

#[derive(Debug, Default)]
pub struct Merged {
    pub added: usize,
    pub replaced: usize,
    pub same: usize,
    pub kept_here: usize,
    pub conflicts: Vec<String>,
}

/// The `.koma` at `file` into the work at `dir` (made when new). -> what was done.
pub fn import(file: &Path, dir: &Path) -> Result<Merged> {
    let mut f = std::fs::File::open(file)?;
    let entries = read_dir(&mut f)?;
    let man = manifest(&mut f, &entries)?;
    let from = man["by"].as_str().unwrap_or("otra persona").chars().filter(|c| c.is_alphanumeric() || *c == ' ' || *c == '-' || *c == '_').collect::<String>();
    let from = if from.trim().is_empty() { "otra persona".to_string() } else { from.trim().to_string() };
    let shas: BTreeMap<String, (String, u64)> = man["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| Some((x["path"].as_str()?.to_string(), (x["sha256"].as_str().unwrap_or("").to_string(), x["mtime"].as_u64().unwrap_or(0)))))
        .collect();
    std::fs::create_dir_all(dir)?;
    let mut st = state(dir);
    if !dir.join(STATE).exists() && man["id"].is_string() {
        // (a new copy of the work, or one that never exchanged: it takes the incoming work's id)
        st["id"] = man["id"].clone();
    }
    let mut got = Merged::default();
    for e in &entries {
        if e.name == MANIFEST || e.name.ends_with('/') {
            continue;
        }
        if !safe(&e.name) || skipped(&e.name) {
            continue;
        }
        let (sha, mtime) = shas.get(&e.name).cloned().unwrap_or_default();
        let to = dir.join(&e.name);
        let here = to.is_file();
        let here_sha = if here { sha_of(&to).unwrap_or_default() } else { String::new() };
        if here && !sha.is_empty() && here_sha == sha {
            got.same += 1;
            st["seen"][e.name.as_str()] = json!(sha);
            continue;
        }
        let seen = st["seen"][e.name.as_str()].as_str().unwrap_or("").to_string();
        if here && !sha.is_empty() && sha == seen {
            // (unchanged on the other side since the last exchange: what changed here stays)
            got.kept_here += 1;
            continue;
        }
        let dest = if !here {
            got.added += 1;
            to.clone()
        } else if here_sha == seen {
            got.replaced += 1;
            to.clone()
        } else if e.name.ends_with(".psd") || e.name.ends_with(".psb") {
            // (changed on both sides: both kept, the incoming one aside to choose)
            got.conflicts.push(e.name.clone());
            dir.join(CONFLICTS).join(&from).join(&e.name)
        } else if mtime > mtime_ms(&to) {
            got.replaced += 1;
            to.clone()
        } else {
            got.kept_here += 1;
            continue;
        };
        std::fs::create_dir_all(dest.parent().unwrap())?;
        let tmp = dest.with_extension(format!("{}.koma-in", dest.extension().and_then(|x| x.to_str()).unwrap_or("x")));
        {
            let mut out = std::fs::File::create(&tmp)?;
            let mut r = open_entry(&mut f, e)?;
            std::io::copy(&mut r, &mut out)?;
            out.sync_all().ok();
        }
        std::fs::rename(&tmp, &dest)?;
        if mtime > 0 {
            let t = std::time::UNIX_EPOCH + std::time::Duration::from_millis(mtime);
            if let Ok(fh) = std::fs::File::options().write(true).open(&dest) {
                let _ = fh.set_modified(t);
            }
        }
        if dest == to && !sha.is_empty() {
            st["seen"][e.name.as_str()] = json!(sha);
        }
    }
    save_state(dir, &st)?;
    Ok(got)
}

/// The `.koma`'s work: (slug, name, koma id) from its manifest.
pub fn work_of(file: &Path) -> Result<(String, String, String)> {
    let mut f = std::fs::File::open(file)?;
    let entries = read_dir(&mut f)?;
    let m = manifest(&mut f, &entries)?;
    Ok((m["work"]["slug"].as_str().unwrap_or("obra").to_string(), m["work"]["name"].as_str().unwrap_or("").to_string(), m["id"].as_str().unwrap_or("").to_string()))
}

/// The koma id of the work at `dir`, when it has exchanged before.
pub fn id_of(dir: &Path) -> Option<String> {
    std::fs::read(dir.join(STATE)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v["id"].as_str().map(String::from))
}

/// The newest change of the work's own files (ms): what a copy made before it lacks.
pub fn stamp(dir: &Path) -> u64 {
    files(dir, &Scope::Work).iter().map(|f| mtime_ms(&dir.join(f))).max().unwrap_or(0)
}

/// A work some PC took whole (its app's move to the PC, migrate.rs there): when, by whom, at which stamp.
pub const MOVED: &str = ".capikoma/moved.json";
/// How long a moved work stays here unchanged before it goes (the PC's copy is the work then).
pub const MOVED_KEEP_MS: u64 = 30 * 86_400_000;

pub fn mark_moved(dir: &Path, by: &str, stamp: u64) -> Result<()> {
    let v = json!({"at": crate::store::now_ms(), "by": by, "stamp": stamp});
    crate::store::write_atomic(&dir.join(MOVED), serde_json::to_string(&v)?.as_bytes())
}

/// Whether the work at `dir` may go now: moved to a PC over MOVED_KEEP_MS ago and unchanged here since.
pub fn may_go(dir: &Path, now: u64) -> bool {
    let Some(v) = std::fs::read(dir.join(MOVED)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return false };
    let (at, st) = (v["at"].as_u64().unwrap_or(u64::MAX), v["stamp"].as_u64().unwrap_or(0));
    now.saturating_sub(at) > MOVED_KEEP_MS && stamp(dir) <= st
}

/// A path to write a `.koma` being received to, in the library (same disk as where it goes).
pub fn incoming(root: &Path) -> PathBuf {
    root.join(".capikoma").join("tmp").join(format!("in-{}.koma", crate::store::now_ms()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(root: &Path) -> PathBuf {
        let d = root.join("w");
        for (p, b) in [
            ("rules.yaml", "obra:\n  titulo: W\n"),
            ("raw/c1/p001.jpg", "raw1"),
            ("raw/c1/p002.jpg", "raw2"),
            ("pages/c1/p001.psd", "psd1"),
            ("pages/c1/p002.psd", "psd2"),
            ("raw/c2/p001.jpg", "c2raw"),
            (".capikoma/tags.json", "{}"),
            (".capikoma/script/c1/p001.json", "{\"t\":1}"),
            (".capikoma/render/es/c1/p001.png", "big"),
            (".capikoma/history/c1/x.psd", "old"),
            (".capikoma/ai-spend.jsonl", "money"),
        ] {
            let f = d.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b).unwrap();
        }
        d
    }

    fn tmp() -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("koma-test-{}-{}-{k}", std::process::id(), crate::store::now_ms()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_work_goes_out_without_what_is_made_again_and_comes_back_whole() {
        let root = tmp();
        let d = work(&root);
        let all = files(&d, &Scope::Work);
        assert!(all.contains(&"pages/c1/p001.psd".to_string()) && all.contains(&".capikoma/script/c1/p001.json".to_string()));
        assert!(!all.iter().any(|f| f.contains("render") || f.contains("history") || f.contains("ai-spend")), "{all:?}");
        let ch = files(&d, &Scope::Chapter("c1".into()));
        assert!(!ch.iter().any(|f| f.contains("c2")), "{ch:?}");
        let pg = files(&d, &Scope::Pages("c1".into(), vec!["p002".into()]));
        assert!(pg.contains(&"pages/c1/p002.psd".to_string()) && !pg.contains(&"pages/c1/p001.psd".to_string()), "{pg:?}");

        let k = root.join("w.koma");
        let out = std::fs::File::create(&k).unwrap();
        export(&d, "w", "W", &Scope::Work, "Ana", "test", out).unwrap();
        // (another tool reads it too: a plain ZIP)
        let to = root.join("copy");
        let got = import(&k, &to).unwrap();
        assert_eq!(got.added, all.len());
        assert_eq!(std::fs::read_to_string(to.join("pages/c1/p001.psd")).unwrap(), "psd1");
        assert_eq!(id_of(&to), id_of(&d));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_page_changed_on_one_side_comes_over_one_changed_on_both_is_kept_aside() {
        let root = tmp();
        let a = work(&root);
        let k1 = root.join("1.koma");
        export(&a, "w", "W", &Scope::Work, "Ana", "t", std::fs::File::create(&k1).unwrap()).unwrap();
        let b = root.join("b");
        import(&k1, &b).unwrap();
        // (Bea changes p001; Ana changes p002 and, in the meantime, p001 too)
        std::fs::write(b.join("pages/c1/p001.psd"), "psd1-bea").unwrap();
        std::fs::write(a.join("pages/c1/p002.psd"), "psd2-ana").unwrap();
        let k2 = root.join("2.koma");
        export(&b, "w", "W", &Scope::Chapter("c1".into()), "Bea", "t", std::fs::File::create(&k2).unwrap()).unwrap();
        let got = import(&k2, &a).unwrap();
        assert_eq!(std::fs::read_to_string(a.join("pages/c1/p001.psd")).unwrap(), "psd1-bea");
        assert_eq!(std::fs::read_to_string(a.join("pages/c1/p002.psd")).unwrap(), "psd2-ana", "Ana's change stays");
        assert!(got.conflicts.is_empty(), "{got:?}");
        // (now both change p001)
        std::fs::write(a.join("pages/c1/p001.psd"), "ana-again").unwrap();
        std::fs::write(b.join("pages/c1/p001.psd"), "bea-again").unwrap();
        let k3 = root.join("3.koma");
        export(&b, "w", "W", &Scope::Pages("c1".into(), vec!["p001".into()]), "Bea", "t", std::fs::File::create(&k3).unwrap()).unwrap();
        let got = import(&k3, &a).unwrap();
        assert_eq!(got.conflicts, vec!["pages/c1/p001.psd".to_string()]);
        assert_eq!(std::fs::read_to_string(a.join("pages/c1/p001.psd")).unwrap(), "ana-again");
        assert_eq!(std::fs::read_to_string(a.join(".capikoma/koma-conflicts/Bea/pages/c1/p001.psd")).unwrap(), "bea-again");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_moved_work_goes_only_after_its_days_and_unchanged() {
        let root = tmp();
        let d = work(&root);
        let now = crate::store::now_ms();
        assert!(!may_go(&d, now), "never moved");
        mark_moved(&d, "ana", stamp(&d)).unwrap();
        assert!(!may_go(&d, now), "just moved");
        assert!(may_go(&d, now + MOVED_KEEP_MS + 60_000));
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(d.join("pages/c1/p001.psd"), "changed here").unwrap();
        assert!(!may_go(&d, now + MOVED_KEEP_MS + 60_000), "changed after the move: kept");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn names_that_climb_out_are_refused() {
        for bad in ["../x", "/etc/x", "a/../../b", "C:/x", "a\\b"] {
            assert!(!safe(bad), "{bad}");
        }
        assert!(safe("pages/c1/p001.psd"));
    }
}
