//! Builds the browser previews of the chapter being read before they are asked for, so flipping pages and
//! turning layers on reads from the disk cache instead of decoding 15 MB PNGs on the spot. One thread, nearest
//! pages first (the next ones before the previous ones); it steps aside while a pipeline tool runs, and a new
//! page or chapter replaces the old target at once.
//! Before that it makes the small previews (covers, the page grid, the rail) of every page whose raw is new or
//! changed (an upload, and the whole library once at start), so those are never decoded while someone waits.
//! An uploaded page's items are measured too, when nothing else runs: an agent's first call on the page doesn't wait for them.

use crate::config::Config;
use crate::jobs::Queue;
use crate::library::{self, Page};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

/// How many uploaded pages are read at once, at low priority.
const ITEMS_AT_ONCE: usize = 3;

/// The width the browser asks for (`w=2000`).
pub const WIDTH: u32 = 2000;

#[derive(Clone, PartialEq)]
struct Target {
    project: String,
    chapter: String,
    page: String,
    langs: Vec<String>,
}

pub struct Warmer {
    cfg: Arc<Config>,
    queue: Arc<Queue>,
    want: Mutex<Option<Target>>,
    /// Pages whose small previews to make, and whether they come from the start-up sweep (that one steps aside
    /// while a tool runs; an upload's go first and do not wait).
    thumbs: Mutex<VecDeque<(Page, bool)>>,
    wake: Notify,
    /// Uploaded pages whose items (`detect`) no one measured yet.
    items: Mutex<VecDeque<Page>>,
    items_wake: Notify,
}

impl Warmer {
    pub fn new(cfg: Arc<Config>, queue: Arc<Queue>) -> Arc<Self> {
        let w = Arc::new(Self { cfg, queue, want: Mutex::new(None), thumbs: Mutex::new(VecDeque::new()), wake: Notify::new(), items: Mutex::new(VecDeque::new()), items_wake: Notify::new() });
        let me = w.clone();
        tokio::spawn(async move { me.run().await });
        let me = w.clone();
        tokio::spawn(async move { me.make_items().await });
        let me = w.clone();
        tokio::task::spawn_blocking(move || me.sweep());
        w
    }

    /// Every page of the library, covers first: what is already on disk is skipped by a stat.
    fn sweep(&self) {
        let (mut covers, mut rest) = (vec![], vec![]);
        for id in library::list_projects(&self.cfg) {
            let Ok(p) = library::project(&self.cfg, &id) else { continue };
            let dir = self.cfg.root.join(&id);
            let pages = p.chapters.iter().flat_map(|ch| library::list_pages(&dir, ch).into_iter().map(move |pg| (ch.clone(), pg)));
            for (i, (chapter, page)) in pages.enumerate() {
                let page = Page { project: id.clone(), chapter, page, dir: dir.clone() };
                if i == 0 { covers.push(page) } else { rest.push(page) }
            }
        }
        self.thumbs.lock().unwrap().extend(covers.into_iter().chain(rest).map(|p| (p, true)));
        self.wake.notify_one();
    }

    /// A page's raw is new or changed: make its small previews now.
    pub fn thumbs(&self, page: &Page) {
        self.thumbs.lock().unwrap().push_front((page.clone(), false));
        self.wake.notify_one();
    }

    /// A page just uploaded: its items, once nothing else runs.
    pub fn items(&self, page: &Page) {
        self.items.lock().unwrap().push_back(page.clone());
        self.items_wake.notify_one();
    }

    /// One page at a time, at low priority, in the arrival order, each when no job runs: what the guide's first call runs
    /// (`first_contact`), about 20 s on a raw nobody measured. It's kept on disk; an agent that gets there first makes it itself.
    async fn make_items(self: Arc<Self>) {
        // (a chapter's pages side by side, whatever else runs: waiting for the queue to be idle left an agent working on
        // another page with nothing read ahead, and each page's first call waited for its own)
        let room = Arc::new(tokio::sync::Semaphore::new(ITEMS_AT_ONCE));
        loop {
            let next = self.items.lock().unwrap().pop_front();
            let Some(page) = next else {
                self.items_wake.notified().await;
                continue;
            };
            let Ok(place) = room.clone().acquire_owned().await else { return };
            while crate::jobs::memory_short() {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            // (a page whose chapter was renamed or removed after it was queued: nothing to read, nothing to say)
            if library_raw_gone(&page) {
                drop(place);
                continue;
            }
            let me = self.clone();
            tokio::spawn(async move {
                if let Err(e) = detect(&me.cfg, &page).await {
                    tracing::warn!("items of {}: {e}", page.key());
                }
                drop(place);
            });
        }
    }

    /// Makes the pending small previews, the uploads' first; the sweep's wait while a chapter is being warmed.
    async fn make_thumbs(&self, cache: &std::path::Path) {
        loop {
            let next = {
                let mut q = self.thumbs.lock().unwrap();
                match q.front() {
                    Some((_, true)) if self.current().is_some() => None,
                    _ => q.pop_front(),
                }
            };
            let Some((page, sweep)) = next else { return };
            while sweep && self.queue.busy() {
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            let c = cache.to_path_buf();
            let _ = tokio::task::spawn_blocking(move || {
                if !crate::images::thumbs_cached(&c, &page, "raw") {
                    let _ = crate::images::thumbs(&c, &page, "raw");
                }
            })
            .await;
        }
    }

    /// The user is looking at this page: warm its chapter around it.
    pub fn focus(&self, page: &Page, langs: &[String]) {
        let t = Target { project: page.project.clone(), chapter: page.chapter.clone(), page: page.page.clone(), langs: langs.to_vec() };
        let mut want = self.want.lock().unwrap();
        if want.as_ref() != Some(&t) {
            *want = Some(t);
            self.wake.notify_one();
        }
    }

    fn current(&self) -> Option<Target> {
        self.want.lock().unwrap().clone()
    }

    async fn run(self: Arc<Self>) {
        let cache = self.cfg.state_dir().join("cache");
        loop {
            self.make_thumbs(&cache).await;
            let Some(t) = self.current() else {
                if self.thumbs.lock().unwrap().is_empty() {
                    self.wake.notified().await;
                }
                continue;
            };
            let dir = self.cfg.root.join(&t.project);
            let (d, ch) = (dir.clone(), t.chapter.clone());
            let pages = tokio::task::spawn_blocking(move || library::list_pages(&d, &ch)).await.unwrap_or_default();
            let at = pages.iter().position(|p| *p == t.page).unwrap_or(0);
            // at, at+1, at-1, at+2, at+3, at-2, … : reading forward is the common case.
            let mut order = vec![at];
            for k in 1..pages.len() {
                order.extend([at + 2 * k - 1, at + 2 * k].into_iter().filter(|&i| i < pages.len()));
                if k <= at {
                    order.push(at - k);
                }
            }
            order.dedup();
            let layers: Vec<String> = ["raw", "clean", "up"].iter().map(|s| s.to_string()).chain(t.langs.iter().cloned()).collect();
            let mut moved = false;
            'pages: for i in order {
                let page = Page { project: t.project.clone(), chapter: t.chapter.clone(), page: pages[i].clone(), dir: dir.clone() };
                for layer in &layers {
                    loop {
                        if self.current().as_ref() != Some(&t) || self.thumbs.lock().unwrap().front().is_some_and(|(_, sweep)| !*sweep) {
                            moved = true;
                            break 'pages;
                        }
                        if !self.queue.busy() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                    let (c, p, l) = (cache.clone(), page.clone(), layer.clone());
                    let _ = tokio::task::spawn_blocking(move || {
                        if !crate::images::preview_cached(&c, &p, &l, WIDTH) {
                            let _ = crate::images::preview(&c, &p, &l, WIDTH);
                        }
                    })
                    .await;
                }
            }
            if !moved {
                let mut want = self.want.lock().unwrap();
                if want.as_ref() == Some(&t) {
                    *want = None;
                }
            }
        }
    }
}

/// `page.py agent-tool detect` as the guide asks it, its answer left to its cache.
async fn detect(cfg: &Config, page: &Page) -> anyhow::Result<()> {
    use tokio::io::AsyncWriteExt;
    let t = &cfg.tools;
    // (low priority where there is `nice`; a PC on Windows runs it as it is)
    let mut cmd = if cfg!(unix) {
        let mut c = tokio::process::Command::new("nice");
        c.args(["-n", "10"]).arg(&t.python);
        c
    } else {
        tokio::process::Command::new(&t.python)
    };
    let mut child = cmd
        .arg(cfg.tool(&t.page))
        .args(["agent-tool", page.project.as_str(), page.chapter.as_str(), page.page.as_str()])
        .env("CAPIKOMA_ROOT", &cfg.root)
        .current_dir(&t.cwd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    if let Some(mut si) = child.stdin.take() {
        si.write_all(br#"{"name":"detect","args":{"scale":1,"raw":true}}"#).await?;
    }
    let done = tokio::time::timeout(Duration::from_secs(180), child.wait()).await;
    let code = done.map_err(|_| anyhow::anyhow!("took too long"))??;
    anyhow::ensure!(code.success(), "exit {code}");
    Ok(())
}

/// The page's raw is no longer where it was queued (its chapter renamed, moved or deleted since).
fn library_raw_gone(page: &Page) -> bool {
    !crate::library::list_pages(&page.dir, &page.chapter).iter().any(|p| *p == page.page)
}
