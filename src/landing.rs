//! The landing at the server's root (`/capikoma/`), the only page the server shows (the web app is off): the Windows
//! download of the native app, read from the release manifest every native release uploads (`latest.json`, scripts/native-release.sh), so a release updates the page by
//! itself. The manifest is kept a few minutes in memory; when it can't be read the last good one stays. The page also
//! explains what Capikoma is; signing in is the app's.

use serde::Deserialize;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// How long a read manifest is used before asking again; a failed read is tried again sooner.
const FRESH: Duration = Duration::from_secs(300);
const RETRY: Duration = Duration::from_secs(60);

const PAGE: &str = include_str!("landing.html");

/// What the page shows of the latest release.
#[derive(Debug, Clone, PartialEq)]
pub struct Release {
    pub version: String,
    pub url: String,
    /// Bytes of the installer.
    pub size: Option<u64>,
    /// `2026-11-04T18:00:00Z`.
    pub date: Option<String>,
    /// The CHANGELOG entry's bullets (markdown).
    pub notes: String,
}

#[derive(Deserialize)]
struct Manifest {
    version: String,
    #[serde(default)]
    notes: String,
    #[serde(default)]
    pub_date: Option<String>,
    platforms: HashMap<String, Platform>,
}

#[derive(Deserialize)]
struct Platform {
    url: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Default)]
struct Cache {
    last: Option<Release>,
    asked: Option<Instant>,
    /// Installer sizes by URL (a release's URL never changes).
    sizes: HashMap<String, u64>,
}

pub struct Landing {
    manifest: String,
    http: reqwest::Client,
    cache: tokio::sync::Mutex<Cache>,
}

impl Landing {
    pub fn new(manifest: &str) -> Self {
        let http = reqwest::Client::builder().timeout(Duration::from_secs(5)).build().unwrap_or_default();
        Self { manifest: manifest.to_string(), http, cache: Default::default() }
    }

    /// The latest release (the last good one when the manifest can't be read now), `None` if it never could.
    pub async fn release(&self) -> Option<Release> {
        // (one request asks while the others wait for its answer)
        let mut c = self.cache.lock().await;
        let wait = if c.last.is_some() { FRESH } else { RETRY };
        if c.asked.is_some_and(|t| t.elapsed() < wait) {
            return c.last.clone();
        }
        c.asked = Some(Instant::now());
        match self.read().await {
            Ok(mut r) => {
                if r.size.is_none() {
                    r.size = match c.sizes.get(&r.url) {
                        Some(&n) => Some(n),
                        None => self.head_size(&r.url).await,
                    };
                }
                if let Some(n) = r.size {
                    c.sizes.insert(r.url.clone(), n);
                }
                c.last = Some(r);
            }
            Err(e) => tracing::warn!("landing: the release manifest {} can't be read ({e:#}); the last good one stays", self.manifest),
        }
        c.last.clone()
    }

    /// The next request asks the manifest again.
    #[cfg(test)]
    pub async fn expire(&self) {
        self.cache.lock().await.asked = None;
    }

    async fn read(&self) -> anyhow::Result<Release> {
        let res = self.http.get(&self.manifest).send().await?.error_for_status()?;
        parse(&res.text().await?)
    }

    async fn head_size(&self, url: &str) -> Option<u64> {
        let res = self.http.head(url).send().await.ok()?.error_for_status().ok()?;
        res.headers().get(reqwest::header::CONTENT_LENGTH)?.to_str().ok()?.parse().ok().filter(|&n| n > 0)
    }
}

fn parse(json: &str) -> anyhow::Result<Release> {
    let m: Manifest = serde_json::from_str(json)?;
    let p = m.platforms.get("windows-x86_64").ok_or_else(|| anyhow::anyhow!("no windows-x86_64 in it"))?;
    let ok = |s: &str| !s.is_empty() && s.len() < 40 && s.chars().all(|c| c.is_ascii_alphanumeric() || ".-+".contains(c));
    if !ok(&m.version) || !(p.url.starts_with("https://") || p.url.starts_with("http://")) {
        anyhow::bail!("a version or URL that isn't one");
    }
    Ok(Release { version: m.version, url: p.url.clone(), size: p.size, date: m.pub_date, notes: m.notes })
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// `**bold**` in an escaped line.
fn bold(s: &str) -> String {
    if s.matches("**").count() % 2 == 1 {
        return s.to_string();
    }
    s.split("**").enumerate().map(|(i, part)| if i % 2 == 1 { format!("<b>{part}</b>") } else { part.to_string() }).collect()
}

/// 43 MB, 9,6 MB (Spanish decimals).
fn size_text(n: u64) -> String {
    let mb = n as f64 / 1_000_000.0;
    let s = if mb >= 10.0 { format!("{mb:.0}") } else { format!("{mb:.1}").replace('.', ",") };
    format!("{s} MB")
}

/// `2026-11-04T…` as "4 de noviembre de 2026".
fn date_text(d: &str) -> Option<String> {
    const MONTHS: [&str; 12] = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];
    let mut it = d.get(..10)?.split('-').map(|x| x.parse::<usize>().ok());
    let (y, m, day) = (it.next()??, it.next()??, it.next()??);
    Some(format!("{day} de {} de {y}", MONTHS.get(m.checked_sub(1)?)?))
}

/// The page, with `v` the assets' version (favicon.svg?v=…).
pub fn render(r: Option<&Release>, v: &str) -> String {
    let (download, short, news) = match r {
        Some(r) => {
            let facts: Vec<String> = [Some(format!("Versión {}", esc(&r.version))), r.size.map(size_text), r.date.as_deref().and_then(date_text)].into_iter().flatten().collect();
            let download = format!(
                r##"<a class="btn go big" href="{url}" download>{DOWNLOAD_ICON}Descargar para Windows</a>
    <p class="facts num">{}</p>
    <p class="smart">Si Windows dice que protegió tu PC, pulsa Más información y luego Ejecutar de todas formas.</p>"##,
                facts.join(r#"<i class="dv"></i>"#),
                url = esc(&r.url),
            );
            let short = format!(r#"<a class="btn go" href="{}" download>{DOWNLOAD_ICON}Descargar para Windows</a>"#, esc(&r.url));
            // (a visitor reads headlines: each note's bold lead, the first four; the rest is for the app)
            let items: Vec<String> = r.notes.lines().filter_map(|l| l.trim().strip_prefix("- ")).take(4).map(|l| format!("<li>{}</li>", esc(&headline(l.trim())))).collect();
            let news = if items.is_empty() {
                String::new()
            } else {
                format!(
                    "<section class=\"sec\" aria-labelledby=\"h-news\">\n    <h2 id=\"h-news\">Novedades de la versión {}</h2>\n    <div class=\"body\">\n      <ul class=\"news\">\n        {}\n      </ul>\n    </div>\n  </section>",
                    esc(&r.version),
                    items.join("\n        ")
                )
            };
            (download, short, news)
        }
        None => (
            r##"<p class="down">La descarga no responde ahora. Vuelve a intentarlo en unos minutos.</p>"##.to_string(),
            String::new(),
            String::new(),
        ),
    };
    // (the invitation's second button: beside Abrir en Capikoma, not a second gradient one)
    let plain = short.replace("btn go", "btn");
    PAGE.replace("{V}", v).replace("{DOWNLOAD}", &download).replace("{DOWNLOAD_SHORT}", &short).replace("{DOWNLOAD_PLAIN}", &plain).replace("{NEWS}", &news)
}

/// A note's headline: its **bold** lead without the marks and the closing period, else the note up to its first
/// sentence.
fn headline(note: &str) -> String {
    let t = note.strip_prefix("**").and_then(|r| r.split_once("**")).map(|(h, _)| h).unwrap_or_else(|| note.split_once(". ").map(|(h, _)| h).unwrap_or(note));
    t.replace("**", "").trim().trim_end_matches(['.', ',', ':']).trim().to_string()
}

/// Lucide's download.
const DOWNLOAD_ICON: &str = r#"<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/></svg>"#;

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"{"version": "3.5.0", "notes": "- Se actualiza **sin interrumpirte**.\n- Botones <nuevos>.", "pub_date": "2026-11-04T18:00:00Z",
        "platforms": {"windows-x86_64": {"signature": "c2ln", "url": "https://r2.example/capikoma/native/3.5.0/Capikoma_3.5.0_x64-setup.exe", "size": 43210000}}}"#;

    #[test]
    fn the_page_shows_the_manifests_release() {
        let r = parse(GOOD).unwrap();
        assert_eq!((r.version.as_str(), r.size), ("3.5.0", Some(43_210_000)));
        let html = render(Some(&r), "abc");
        assert!(html.contains(r#"href="https://r2.example/capikoma/native/3.5.0/Capikoma_3.5.0_x64-setup.exe""#));
        assert!(html.contains("Versión 3.5.0<i class=\"dv\"></i>43 MB<i class=\"dv\"></i>4 de noviembre de 2026"), "{html}");
        assert!(html.contains("Novedades de la versión 3.5.0"));
        assert!(html.contains("<li>Se actualiza sin interrumpirte</li>") && html.contains("<li>Botones &lt;nuevos&gt;</li>"), "{html}");
        assert!(html.contains("favicon.svg?v=abc") && html.contains("bricolage-grotesque.woff2?v=abc"));
        assert!(["{V}", "{DOWNLOAD}", "{DOWNLOAD_SHORT}", "{DOWNLOAD_PLAIN}", "{NEWS}"].iter().all(|k| !html.contains(k)), "every slot filled");
        assert!(!html.contains('—') && !html.contains('·'), "no em dashes or middle dots in the copy");
    }

    #[test]
    fn the_editors_picture_beside_the_download() {
        let html = render(Some(&parse(GOOD).unwrap()), "abc");
        let (hero, _) = html.split_once("</header>").unwrap();
        // (in the hero with the button, versioned like the other assets, its size said so nothing moves when it comes)
        assert!(hero.contains("Descargar para Windows") && hero.contains(r#"<img src="editor.webp?v=abc" width="1600" height="1000" alt="El editor de Capikoma"#), "{hero}");
        // (light on bytes: a WebP of the size it says)
        let b = include_bytes!("../site/editor.webp");
        assert!(b.len() < 300_000, "{} bytes", b.len());
        let img = image::load_from_memory_with_format(b, image::ImageFormat::WebP).unwrap();
        assert_eq!((img.width(), img.height()), (1600, 1000));
    }

    #[test]
    fn the_news_are_headlines_four_at_most() {
        assert_eq!(headline("**Capibot es un chat.** Le escribes y te contesta."), "Capibot es un chat");
        assert_eq!(headline("Algo cambió. Y más detalle."), "Algo cambió");
        let notes: String = (1..=6).map(|i| format!("- **Novedad {i}.** Detalle técnico largo.\n")).collect();
        let r = Release { notes, ..parse(GOOD).unwrap() };
        let html = render(Some(&r), "v");
        assert!(html.contains("<li>Novedad 4</li>") && !html.contains("Novedad 5") && !html.contains("Detalle técnico"), "{html}");
    }

    #[test]
    fn a_manifest_that_isnt_one_is_refused() {
        assert!(parse("{").is_err());
        assert!(parse(r#"{"version": "3.5.0", "platforms": {}}"#).is_err(), "no Windows build");
        assert!(parse(r#"{"version": "<b>", "platforms": {"windows-x86_64": {"url": "https://x/a.exe"}}}"#).is_err());
        assert!(parse(r#"{"version": "3.5.0", "platforms": {"windows-x86_64": {"url": "javascript:alert(1)"}}}"#).is_err());
        let r = parse(r#"{"version": "3.5.0", "platforms": {"windows-x86_64": {"url": "https://x/a.exe", "signature": "s"}}}"#).unwrap();
        assert_eq!((r.size, r.date.as_deref(), r.notes.as_str()), (None, None, ""));
        let html = render(Some(&r), "v");
        assert!(html.contains("Versión 3.5.0</p>") && !html.contains("Novedades"), "only what is known");
        let none = render(None, "v");
        assert!(none.contains("La descarga no responde ahora") && !none.contains("Descargar para Windows"), "no button to nowhere");
    }

    #[test]
    fn sizes_and_dates_read_in_spanish() {
        assert_eq!(size_text(9_640_000), "9,6 MB");
        assert_eq!(size_text(101_400_000), "101 MB");
        assert_eq!(date_text("2026-01-09T00:00:00Z").as_deref(), Some("9 de enero de 2026"));
        assert_eq!(date_text("2026-13-01"), None);
        assert_eq!(date_text("hoy"), None);
        assert_eq!(bold("a **b** c"), "a <b>b</b> c");
        assert_eq!(bold("a ** b"), "a ** b");
    }
}
