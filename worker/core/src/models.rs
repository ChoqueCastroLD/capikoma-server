//! The AI models Capikoma needs on this PC, one list ([`MODELS`]) and one download for everything: the welcome's
//! Descargar modelos, the editor's Quitar con IA and this worker all ask [`store`], so a file another of them is
//! fetching is waited for, never fetched twice. One folder, `<data>/models` (`%LOCALAPPDATA%\Capikoma\models`):
//! Capishot's model store in the editor reads it directly, and every `capishot-cli` session gets it as
//! `PHOTOCRAFT_AI_MODELS`, so the upscales find their weights there.
//!
//! The files are Capishot's (its catalog's names, sizes and SHA-256, from `https://r2.capichan.com/capishot/models/`),
//! written the way its model store writes them: `.<file>.part` while they arrive (resumed with a Range request after
//! an interruption), renamed into place once their size and hash are right, a `<file>.sha256` beside each one that
//! was checked, so the hash is computed once per file and never again at start.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

/// One weight file.
#[derive(Debug, PartialEq, Eq)]
pub struct Model {
    /// Capishot's id for it.
    pub id: &'static str,
    /// As the welcome lists it.
    pub name: &'static str,
    pub file: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

const MJ2: u64 = 33_472_214;
const MJ4: u64 = 33_461_846;

macro_rules! m {
    ($id:literal, $name:literal, $file:literal, $bytes:expr, $sha:literal) => {
        Model { id: $id, name: $name, file: $file, bytes: $bytes, sha256: $sha }
    };
}

/// Everything the app runs: Manga LaMa (Quitar con IA, the studio's cleans), the text mask model (Limpieza's Selección de texto) and the upscales the worker's `auto`
/// picks: MangaJaNai by the page's height for grayscale pages (Capishot's `mangajanai::select`), IllustrationJaNai V3
/// detail (FDAT) for colour, each at 2x and 4x (the studio's works use both scales).
pub static MODELS: [Model; 18] = [
    m!("manga-lama", "Manga LaMa", "manga-lama-f16.safetensors", 101_904_726, "969b3abd517fadeb7ae92164f0bf364766924b6550da0e9a509fd9742d449733"),
    m!("manga-text-mask", "Máscara de texto", "manga-text-mask-shin3.onnx", 30_821_715, "a0dc1bf6ce533beec484f61b32986d0c3e67c8d30bd06b11b82782f974c0a3d6"),
    m!("mangajanai-v1-2x-1200p", "MangaJaNai 2x, 1200p", "2x_MangaJaNai_1200p_V1_ESRGAN_70k.safetensors", MJ2, "77d3274d9e0bbf72f3675d0eaf1e8aea79b4124623a022603dda93f87d80a74f"),
    m!("mangajanai-v1-2x-1300p", "MangaJaNai 2x, 1300p", "2x_MangaJaNai_1300p_V1_ESRGAN_75k.safetensors", MJ2, "e440654f3ac435539fcccbac86cf2813b50ac533cf7c0dbeceaf61eefffc5e13"),
    m!("mangajanai-v1-2x-1400p", "MangaJaNai 2x, 1400p", "2x_MangaJaNai_1400p_V1_ESRGAN_70k.safetensors", MJ2, "717f0248d56ffe2f41f1cf40326c811cc187abb7e74e6c9477ae7ede90d9b2a6"),
    m!("mangajanai-v1-2x-1500p", "MangaJaNai 2x, 1500p", "2x_MangaJaNai_1500p_V1_ESRGAN_90k.safetensors", MJ2, "711bcc0b6b7d00bb068886695efeae0a7f14a41f7086833d92480f7819e75a7c"),
    m!("mangajanai-v1-2x-1600p", "MangaJaNai 2x, 1600p", "2x_MangaJaNai_1600p_V1_ESRGAN_90k.safetensors", MJ2, "d69ed784b0296792cd0a8876cf4a8162e7fe714ade0d061a7eb6ecf8a3047273"),
    m!("mangajanai-v1-2x-1920p", "MangaJaNai 2x, 1920p", "2x_MangaJaNai_1920p_V1_ESRGAN_70k.safetensors", MJ2, "5f8af7ce3caa2b8db60ad8f80248868568aa34969bd76c2626cef39a6764f86a"),
    m!("mangajanai-v1-2x-2048p", "MangaJaNai 2x, 2048p", "2x_MangaJaNai_2048p_V1_ESRGAN_95k.safetensors", MJ2, "3c03f46781ae68230a13e731f07d98216b0ff9354f04d4ff0ef11e7e434a55d6"),
    m!("mangajanai-v1-4x-1200p", "MangaJaNai 4x, 1200p", "4x_MangaJaNai_1200p_V1_ESRGAN_70k.safetensors", MJ4, "393dd063f4fca32c226439a3ac664eaec9154a230094e0a526f31111db6770e7"),
    m!("mangajanai-v1-4x-1300p", "MangaJaNai 4x, 1300p", "4x_MangaJaNai_1300p_V1_ESRGAN_75k.safetensors", MJ4, "8d1cb08e0a4c20e3521cdd0709e9e2ddaf7866ef11a997b63f6f422f2171fe9d"),
    m!("mangajanai-v1-4x-1400p", "MangaJaNai 4x, 1400p", "4x_MangaJaNai_1400p_V1_ESRGAN_105k.safetensors", MJ4, "5709956bc9cd5574a470f8cb6c4bdfd3c60dc63b32b30ca73a3b332d4f3d0fe1"),
    m!("mangajanai-v1-4x-1500p", "MangaJaNai 4x, 1500p", "4x_MangaJaNai_1500p_V1_ESRGAN_105k.safetensors", MJ4, "9802b24ed638b60427e9a6ce3b013b0f4235dedfdc6d4408fbe83a14a20383fe"),
    m!("mangajanai-v1-4x-1600p", "MangaJaNai 4x, 1600p", "4x_MangaJaNai_1600p_V1_ESRGAN_70k.safetensors", MJ4, "c3d4f844e61fec52ac229ff3ee6ed2b0ec3bdaed5d89e6fbb9675d9a04a87580"),
    m!("mangajanai-v1-4x-1920p", "MangaJaNai 4x, 1920p", "4x_MangaJaNai_1920p_V1_ESRGAN_105k.safetensors", MJ4, "07018e68fa9bc52d9bd9be1bc7ab5247b62134058118074286169790f7fd2e95"),
    m!("mangajanai-v1-4x-2048p", "MangaJaNai 4x, 2048p", "4x_MangaJaNai_2048p_V1_ESRGAN_70k.safetensors", MJ4, "6bfee445b00d823de29425fc08ef946ec503e8c9cc7dcc6c588db8bcfa8a9122"),
    m!("illustrationjanai-v3-detail-2x", "IllustrationJaNai V3 detail 2x (color)", "2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors", 16_198_963, "8ff2ba0b970e6939f3711077f5260fcded16b8388a939a27f153c687ff5da3e0"),
    m!("illustrationjanai-v3-detail-4x", "IllustrationJaNai V3 detail 4x (color)", "4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors", 16_160_075, "87badd2462ec4fe9a4d6a1e971d27cabb17540961ac588a534a7f6e0b9e135cd"),
];

/// The text mask models before Shin3 (`manga-text-mask` and `-precise`), their checked marks and what was left of a download.
const OLD_FILES: [&str; 6] = [
    "manga-text-mask.onnx",
    "manga-text-mask.onnx.sha256",
    ".manga-text-mask.onnx.part",
    "manga-text-mask-precise.onnx",
    "manga-text-mask-precise.onnx.sha256",
    ".manga-text-mask-precise.onnx.part",
];

/// The colour upscale for `scale` (2 or 4): IllustrationJaNai V3 detail, what the studio's pipeline used.
pub fn colour_upscale(scale: u64) -> &'static str {
    if scale <= 2 { "illustrationjanai-v3-detail-2x" } else { "illustrationjanai-v3-detail-4x" }
}

/// Manga LaMa's place in [`MODELS`].
pub const LAMA: usize = 0;

/// The text mask model's place in [`MODELS`].
pub const TEXTMASK: usize = 1;

/// The upscales' places in [`MODELS`].
pub fn upscales() -> std::ops::Range<usize> {
    2..MODELS.len()
}

/// All of them, in bytes.
pub fn total_bytes() -> u64 {
    MODELS.iter().map(|m| m.bytes).sum()
}

/// Where one file stands on this PC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Have {
    /// Not here; `part` bytes kept from a download cut short (it goes on from there).
    Missing { part: u64 },
    /// Here at its size, its hash not checked yet (in the background, once).
    Present,
    /// Here, size and hash right.
    Ready,
    /// Waiting its turn in the download.
    Queued { part: u64 },
    /// Arriving: `done` bytes of the file's.
    Downloading { done: u64 },
    /// The last try failed, said for a person; `part` bytes kept.
    Failed { why: String, part: u64 },
}

impl Have {
    /// Usable now: the gate opens on these.
    pub fn here(&self) -> bool {
        matches!(self, Have::Present | Have::Ready)
    }

    /// The file's bytes on disk so far.
    pub fn bytes(&self, size: u64) -> u64 {
        match self {
            Have::Present | Have::Ready => size,
            Have::Missing { part } | Have::Queued { part } | Have::Failed { part, .. } => *part,
            Have::Downloading { done } => *done,
        }
    }
}

/// Every file's state at one moment, with the download's speed.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub have: Vec<Have>,
    /// Each file's size.
    pub sizes: Vec<u64>,
    /// Bytes per second over the last seconds (0 until measured).
    pub speed: f64,
}

impl Snapshot {
    pub fn all_here(&self) -> bool {
        self.have.iter().all(Have::here)
    }

    pub fn done_bytes(&self) -> u64 {
        self.have.iter().zip(&self.sizes).map(|(h, &n)| h.bytes(n)).sum()
    }

    pub fn total_bytes(&self) -> u64 {
        self.sizes.iter().sum()
    }

    /// Something arriving or waiting its turn.
    pub fn busy(&self) -> bool {
        self.have.iter().any(|h| matches!(h, Have::Queued { .. } | Have::Downloading { .. }))
    }

    /// Seconds left at the measured speed.
    pub fn eta_secs(&self) -> Option<f64> {
        let left = self.total_bytes().saturating_sub(self.done_bytes());
        (self.speed > 0.0 && self.busy()).then(|| left as f64 / self.speed)
    }
}

/// How a download starts given the bytes a cut one left: from where it stopped, or over (a part as long as the file
/// or longer is not trusted: its bytes go).
pub fn resume_from(part: u64, bytes: u64) -> u64 {
    if part < bytes { part } else { 0 }
}

/// Where the body the server sent begins, for a request from `asked`: a 206 whose Content-Range starts there goes on;
/// anything else (a 200: the server ignored the range; a range elsewhere) is the whole file from 0.
pub fn body_starts_at(status: u16, content_range: Option<&str>, asked: u64) -> u64 {
    if asked == 0 || status != 206 {
        return 0;
    }
    let start = content_range.and_then(|c| c.trim().strip_prefix("bytes ")).and_then(|r| r.split('-').next()).and_then(|s| s.trim().parse::<u64>().ok());
    if start == Some(asked) { asked } else { 0 }
}

/// Lowercase hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn part_path(dir: &Path, m: &Model) -> PathBuf {
    dir.join(format!(".{}.part", m.file))
}

fn sidecar(dir: &Path, m: &Model) -> PathBuf {
    dir.join(format!("{}.sha256", m.file))
}

/// A part file written to in the last seconds by someone else (Capishot's own store in the editor): its size.
fn growing(part: &Path) -> Option<u64> {
    let m = part.metadata().ok()?;
    let age = m.modified().ok()?.elapsed().unwrap_or_default();
    (age < Duration::from_secs(8)).then_some(m.len())
}

fn part_len(dir: &Path, m: &Model) -> u64 {
    part_path(dir, m).metadata().map_or(0, |p| p.len().min(m.bytes))
}

/// What is on disk for `m` in `dir`, by size and sidecar only (no hashing: cheap enough for the first frame). A file
/// of another size is not this release's: it goes.
pub fn look(dir: &Path, m: &Model) -> Have {
    let path = dir.join(m.file);
    match path.metadata() {
        Ok(meta) if meta.len() == m.bytes => match std::fs::read_to_string(sidecar(dir, m)) {
            Ok(sha) if sha.trim() == m.sha256 => Have::Ready,
            _ => Have::Present,
        },
        Ok(_) => {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(sidecar(dir, m));
            Have::Missing { part: part_len(dir, m) }
        }
        Err(_) => Have::Missing { part: part_len(dir, m) },
    }
}

/// Checks a present file's hash once: right, its sidecar written (`Ready`); wrong, the file deleted (`Missing`).
pub fn verify(dir: &Path, m: &Model) -> Have {
    let path = dir.join(m.file);
    match sha256_file(&path) {
        Ok(sha) if sha == m.sha256 => {
            let _ = std::fs::write(sidecar(dir, m), m.sha256);
            Have::Ready
        }
        Ok(_) => {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(sidecar(dir, m));
            Have::Missing { part: part_len(dir, m) }
        }
        Err(_) => look(dir, m),
    }
}

/// A failed download said for a person.
fn explain(e: &ureq::Error) -> String {
    match e {
        ureq::Error::Status(404, _) => "el archivo no está en el servidor de modelos (404)".into(),
        ureq::Error::Status(c, _) if *c >= 500 => format!("el servidor de modelos falló ({c}): prueba en unos minutos"),
        ureq::Error::Status(c, _) => format!("el servidor de modelos respondió {c}"),
        ureq::Error::Transport(t) => match t.kind() {
            ureq::ErrorKind::Dns => "sin conexión: no se encuentra el servidor de modelos".into(),
            ureq::ErrorKind::ConnectionFailed => "sin conexión con el servidor de modelos".into(),
            ureq::ErrorKind::Io => "la descarga se cortó: Reintentar sigue desde donde quedó".into(),
            _ => "la conexión falló: Reintentar sigue desde donde quedó".into(),
        },
    }
}

fn explain_io(e: &std::io::Error) -> String {
    match e.kind() {
        std::io::ErrorKind::StorageFull => "no queda espacio en el disco".into(),
        std::io::ErrorKind::PermissionDenied => "no se puede escribir en la carpeta de modelos (permiso denegado)".into(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionAborted => {
            "la descarga se cortó: Reintentar sigue desde donde quedó".into()
        }
        _ => {
            crate::warn!("guardando un modelo: {e}");
            "no se pudo guardar el modelo".into()
        }
    }
}

/// The app's one download of the models (see the module's docs).
pub struct Store {
    pub dir: PathBuf,
    list: &'static [Model],
    url: String,
    st: Mutex<Inner>,
    cv: Condvar,
    on_change: Mutex<Vec<Box<dyn Fn() + Send + Sync>>>,
}

struct Inner {
    have: Vec<Have>,
    queue: VecDeque<usize>,
    running: bool,
    /// (when, bytes received this run) for the speed.
    samples: VecDeque<(Instant, u64)>,
    received: u64,
    /// The part files this store wrote (not someone else's growing).
    mine: Vec<bool>,
}

static STORE: OnceLock<Store> = OnceLock::new();
static OCR_STORE: OnceLock<Store> = OnceLock::new();

/// The models that read a raw's text on this PC (Textos' Guion RAW, `capikoma-ocr`): PP-OCRv6 small fine-tuned on
/// manga for Japanese (Apache-2.0) and Capikoma's own reader for Latin scripts, each with its dictionary. Capikoma's own
/// files, in its bucket; fetched when a raw is first read, never asked for at the welcome.
pub static OCR: [Model; 12] = [
    m!("ocr-ja", "Lectura de japonés", "ocr-ja-manga-v6-small.onnx", 21_143_614, "c5cc5038a98c3df3e2d37de5716f603e2b0bcd3536c74078fdd91876a48a25ef"),
    m!("ocr-ja-dict", "Lectura de japonés, caracteres", "ocr-ja-v6.dict.txt", 74_946, "f7aa897ca828a4c7c9e2739c30f9161a33306d532f020bcdb91dcfb664a5507e"),
    // (Capikoma's own reader of comic lettering, trained on the library's fonts and the studio's scripts on the owner's
    // GPU, .bench/ocr/train: 0.61 % character error on Fire Punch's real lines, against 1.60 % for PP-OCRv5 latin, which
    // read this font's U as L)
    m!("ocr-latin", "Lectura de inglés y español", "ocr-latin-capikoma-1.onnx", 10_067_179, "218f37d2370123bdb5efaf4f663af659c39138a78a93a44f679dc9b848c78045"),
    m!("ocr-latin-dict", "Lectura de inglés y español, caracteres", "ocr-latin-capikoma-1.dict.txt", 284, "20fe40ac9872df601399fd9965d3c9cbe327cd09c6aa874b4c5dfde01a9be6a1"),
    // (PP-OCRv5 mobile det: the lines of a text drawn on the art, where pixels alone cut them wrong)
    m!("ocr-lines", "Renglones de un texto", "ocr-lines-v5-mobile.onnx", 4_826_518, "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"),
    // (the raw's script translated on this PC, English to Spanish: Helsinki-NLP's opus-mt-en-es, compressed (Xenova's
    // ONNX, Apache-2.0), read by `capikoma_ocr::translate`; 66 chrF against the owner's approved Fire Punch pages)
    m!("mt-en-es-enc", "Traducción inglés a español", "mt-en-es.encoder.onnx", 52_899_742, "03434edd1147e6c49e22066e9dc5888235e99cc35a6711d1c4ea5b06455d5da9"),
    m!("mt-en-es-dec", "Traducción inglés a español, salida", "mt-en-es.decoder.onnx", 59_842_102, "2b45074cc819f1d901e40510d7bc0781d99327d16c7eca04518c4ee0c3d6ba10"),
    m!("mt-en-es-vocab", "Traducción inglés a español, vocabulario", "mt-en-es.vocab.json", 2_075_400, "81bbfdea327eebd2d8789fa67e5ea64560940b15e5314457f81109cd4c07c6ec"),
    // (Japanese to English, the first half of Japanese to Spanish: FuguMT, staka/fugumt-ja-en, CC BY-SA 4.0, exported
    // to ONNX and compressed here; a draft's quality, 35.8 chrF through English on the owner's approved Kaguya pages)
    m!("mt-ja-en-enc", "Traducción japonés a inglés", "mt-ja-en.encoder.onnx", 35_825_417, "dce0181a80db23d1b477cdf1666d3742d100e4c56416ccab278939fa9c1f3779"),
    m!("mt-ja-en-dec", "Traducción japonés a inglés, salida", "mt-ja-en.decoder.onnx", 58_917_186, "c46e8cb03f9bd5cb93a39b115c79c1047dd0a64d3de0e9718a233732298a2728"),
    m!("mt-ja-en-vocab", "Traducción japonés a inglés, vocabulario", "mt-ja-en.vocab.json", 1_610_168, "0ad2abb038745a04e2cc285ca321b3d22a15e5c00f844b4e080248856d4bae7d"),
    // (the sounds' reader: the same reader taught on, half of it, sounds drawn on the art, a third of those drawn a letter
    // at a time apart (run5, the owner's GPU); it reads only what the other took for a sound: on Fire Punch c001 against
    // run3, sounds read wrong 20 to 17, missed 15 to 13, dialogue 0.96 to 0.95 % character error)
    m!("ocr-latin-sfx", "Lectura de onomatopeyas", "ocr-latin-sfx-2.onnx", 10_067_180, "1527818f86fe846289d1af396a0a8641079550dc298a73f8de7b617697586eec"),
];
/// The sounds' reader in [`OCR`].
pub const SFX_READER: usize = 11;
/// The translators' files in [`OCR`].
pub const MT_EN_ES: [usize; 3] = [5, 6, 7];
pub const MT_JA_EN: [usize; 3] = [8, 9, 10];
/// Where they come from: `CAPIKOMA_OCR_MODELS_URL`, else Capikoma's bucket.
pub const OCR_URL: &str = "https://r2.capichan.com/capikoma/models";

/// The reading models' store: the same folder as the rest, its own list.
pub fn ocr_store() -> &'static Store {
    OCR_STORE.get_or_init(|| {
        let url = std::env::var("CAPIKOMA_OCR_MODELS_URL").ok().filter(|u| !u.trim().is_empty()).unwrap_or_else(|| OCR_URL.into());
        Store::with(dir(), url, &OCR)
    })
}

/// The models' folder: `CAPIKOMA_MODELS` (one folder for several data folders: the test suite's libraries, each with
/// its own data, see the models as a PC that has them), else `<data>/models`.
pub fn dir() -> PathBuf {
    std::env::var_os("CAPIKOMA_MODELS").filter(|d| !d.is_empty()).map(PathBuf::from).unwrap_or_else(|| crate::config::data_dir().join("models"))
}

/// Where the weights are downloaded from: `CAPIKOMA_MODELS_URL`, else the worker's setting (`models` in
/// capikoma.json), else Capishot's bucket.
pub fn base_url() -> String {
    if let Some(u) = std::env::var("CAPIKOMA_MODELS_URL").ok().filter(|u| !u.trim().is_empty()) {
        return u;
    }
    crate::config::Settings::load(&crate::config::data_dir()).0.models_url().to_string()
}

/// This process's store, made on first use: the folder looked at (sizes and sidecars only) and the hashes not yet
/// checked computed on a thread of their own.
pub fn store() -> &'static Store {
    STORE.get_or_init(|| {
        let d = dir();
        forget_old_files(&d);
        if let Some(theirs) = std::env::var_os("LOCALAPPDATA").filter(|_| cfg!(windows)).map(|l| PathBuf::from(l).join("Capishot").join("models")) {
            adopt(&theirs, &d);
        }
        Store::open(d, base_url())
    })
}

/// What a release before this one kept here and nothing reads any more: its room back.
pub fn forget_old_files(dir: &Path) {
    for f in OLD_FILES {
        let _ = std::fs::remove_file(dir.join(f));
    }
}

/// The upscales 3.6.0's worker had fetched through capishot-cli into Capishot's own folder
/// (`%LOCALAPPDATA%\Capishot\models`), linked into ours (a hard link: no copy, Capishot keeps its file): not fetched
/// again. Only files of the right size; their hash is checked once like any other.
pub fn adopt(theirs: &Path, ours: &Path) {
    for m in &MODELS {
        let (from, to) = (theirs.join(m.file), ours.join(m.file));
        if !to.exists() && from.metadata().is_ok_and(|f| f.len() == m.bytes) {
            let _ = std::fs::create_dir_all(ours);
            let _ = std::fs::hard_link(&from, &to);
        }
    }
}

impl Store {
    /// A store over `dir` downloading from `url` (tests make their own; the app uses [`store`]).
    pub fn open(dir: PathBuf, url: String) -> Store {
        Store::with(dir, url, &MODELS)
    }

    /// Over another list (tests: small stand-in files).
    pub fn with(dir: PathBuf, url: String, list: &'static [Model]) -> Store {
        let have = list.iter().map(|m| look(&dir, m)).collect();
        Store { dir, list, url, st: Mutex::new(Inner { have, queue: VecDeque::new(), running: false, samples: VecDeque::new(), received: 0, mine: vec![false; list.len()] }), cv: Condvar::new(), on_change: Mutex::new(vec![]) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.st.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `f` called on every change (the screens drawn again).
    pub fn on_change(&self, f: impl Fn() + Send + Sync + 'static) {
        self.on_change.lock().unwrap_or_else(PoisonError::into_inner).push(Box::new(f));
    }

    fn changed(&self) {
        self.cv.notify_all();
        for f in self.on_change.lock().unwrap_or_else(PoisonError::into_inner).iter() {
            f();
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        let st = self.lock();
        let speed = match (st.samples.front(), st.samples.back()) {
            (Some(a), Some(b)) if b.0 > a.0 && st.running => (b.1 - a.1) as f64 / (b.0 - a.0).as_secs_f64(),
            _ => 0.0,
        };
        Snapshot { have: st.have.clone(), sizes: self.list.iter().map(|m| m.bytes).collect(), speed }
    }

    pub fn have(&self, i: usize) -> Have {
        self.lock().have[i].clone()
    }

    /// The present files whose hash was never checked, checked now on a thread (once per file: the sidecar keeps
    /// it); a wrong one is deleted and fetched again.
    pub fn verify_in_background(&'static self) {
        let todo: Vec<usize> = self.lock().have.iter().enumerate().filter(|(_, h)| **h == Have::Present).map(|(i, _)| i).collect();
        if todo.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new().name("models-verify".into()).spawn(move || {
            for i in todo {
                let h = verify(&self.dir, &self.list[i]);
                let again = !h.here();
                {
                    let mut st = self.lock();
                    if st.have[i] == Have::Present {
                        st.have[i] = h;
                    }
                }
                if again {
                    self.get(&[i]);
                } else {
                    self.changed();
                }
            }
        });
    }

    /// The folder looked at again for the files not here and not on their way (one put there by Capishot's own
    /// store, or by hand): cheap, sizes and sidecars only.
    pub fn rescan(&'static self) {
        let mut moved = false;
        {
            let mut st = self.lock();
            for (i, m) in self.list.iter().enumerate() {
                if matches!(st.have[i], Have::Missing { .. } | Have::Failed { .. }) {
                    let h = look(&self.dir, m);
                    if h.here() {
                        st.have[i] = h;
                        moved = true;
                    } else if let (Have::Missing { part }, Have::Missing { part: was }) = (&h, &st.have[i]) {
                        if part != was {
                            st.have[i] = h;
                            moved = true;
                        }
                    }
                }
            }
        }
        if moved {
            self.changed();
            self.verify_in_background();
        }
    }

    /// Every file not here, downloaded one after another (Descargar modelos; Reintentar after a failure).
    pub fn get_all(&'static self) {
        let all: Vec<usize> = (0..self.list.len()).collect();
        self.get(&all);
    }

    /// These files queued unless here, arriving or already queued; the download thread started if idle.
    pub fn get(&'static self, which: &[usize]) {
        let mut st = self.lock();
        for &i in which {
            match st.have[i].clone() {
                Have::Missing { part } | Have::Failed { part, .. } => {
                    st.have[i] = Have::Queued { part };
                    st.queue.push_back(i);
                }
                _ => {}
            }
        }
        if !st.running && !st.queue.is_empty() {
            st.running = true;
            st.samples.clear();
            st.received = 0;
            if std::thread::Builder::new().name("models-download".into()).spawn(move || self.run()).is_err() {
                st.running = false;
            }
        }
        drop(st);
        self.changed();
    }

    /// Waits until these files are here (fetching what is missing); the first failure's words otherwise. `tick`
    /// every second with the snapshot (the worker's line).
    pub fn wait(&'static self, which: &[usize], mut tick: impl FnMut(&Snapshot)) -> Result<(), String> {
        self.get(which);
        loop {
            let st = self.lock();
            if which.iter().all(|&i| st.have[i].here()) {
                return Ok(());
            }
            if let Some((i, why)) = which.iter().find_map(|&i| match &st.have[i] {
                Have::Failed { why, .. } => Some((i, why.clone())),
                Have::Missing { .. } => Some((i, "no se descargó".into())),
                _ => None,
            }) {
                return Err(format!("{}: {why}", self.list[i].name));
            }
            let (st, _) = self.cv.wait_timeout(st, Duration::from_secs(1)).unwrap_or_else(PoisonError::into_inner);
            drop(st);
            tick(&self.snapshot());
        }
    }

    fn run(&'static self) {
        loop {
            let Some(i) = self.lock().queue.pop_front() else {
                self.lock().running = false;
                self.changed();
                return;
            };
            let m = &self.list[i];
            // (someone else, Capishot's own store, writing the same part file: waited for, then looked at again)
            let part = part_path(&self.dir, m);
            let mine = self.lock().mine[i];
            while !mine && growing(&part).is_some() && !self.dir.join(m.file).exists() {
                std::thread::sleep(Duration::from_secs(1));
            }
            self.lock().mine[i] = true;
            let mut h = look(&self.dir, m);
            if !h.here() {
                h = match self.fetch(i) {
                    Ok(()) => Have::Ready,
                    // (it arrived damaged: once more from nothing)
                    Err(None) => match self.fetch(i) {
                        Ok(()) => Have::Ready,
                        Err(why) => Have::Failed { why: why.unwrap_or_else(|| "el archivo llegó dañado dos veces".into()), part: 0 },
                    },
                    Err(Some(why)) => Have::Failed { why, part: part.metadata().map_or(0, |p| p.len().min(m.bytes)) },
                };
            } else if h == Have::Present {
                h = verify(&self.dir, m);
            }
            self.lock().have[i] = h;
            self.changed();
        }
    }

    /// One file: resumed from its part, hashed as it arrives, renamed into place with its sidecar. `Err(None)`: it
    /// arrived whole but damaged (deleted); `Err(Some(why))`: the bytes so far kept.
    fn fetch(&self, i: usize) -> Result<(), Option<String>> {
        let m = &self.list[i];
        let part = part_path(&self.dir, m);
        std::fs::create_dir_all(&self.dir).map_err(|e| Some(explain_io(&e)))?;
        let have = part.metadata().map_or(0, |p| p.len());
        let from = resume_from(have, m.bytes);
        let url = format!("{}/{}", self.url.trim_end_matches('/'), m.file);
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(60)).build();
        let mut req = agent.get(&url);
        if from > 0 {
            req = req.set("Range", &format!("bytes={from}-"));
        }
        let r = req.call().map_err(|e| Some(explain(&e)))?;
        let start = body_starts_at(r.status(), r.header("Content-Range"), from);
        let mut hash = Sha256::new();
        if start > 0 {
            // (what came before, into the hash)
            let mut f = std::fs::File::open(&part).map_err(|e| Some(explain_io(&e)))?;
            let mut buf = vec![0u8; 1 << 20];
            let mut left = start;
            while left > 0 {
                let n = f.read(&mut buf[..left.min(1 << 20) as usize]).map_err(|e| Some(explain_io(&e)))?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
                left -= n as u64;
            }
        }
        let mut out = std::fs::OpenOptions::new().create(true).write(true).truncate(start == 0).open(&part).map_err(|e| Some(explain_io(&e)))?;
        if start > 0 {
            out.set_len(start).map_err(|e| Some(explain_io(&e)))?;
            std::io::Seek::seek(&mut out, std::io::SeekFrom::Start(start)).map_err(|e| Some(explain_io(&e)))?;
        }
        let mut done = start;
        self.progress(i, done, 0);
        let mut rd = r.into_reader();
        let mut buf = vec![0u8; 1 << 16];
        let mut last = Instant::now();
        loop {
            let n = rd.read(&mut buf).map_err(|e| Some(explain_io(&e)))?;
            if n == 0 {
                break;
            }
            done += n as u64;
            if done > m.bytes {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(None);
            }
            hash.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| Some(explain_io(&e)))?;
            if last.elapsed() >= Duration::from_millis(100) {
                last = Instant::now();
                self.progress(i, done, n as u64);
            } else {
                self.lock().received += n as u64;
            }
        }
        out.flush().map_err(|e| Some(explain_io(&e)))?;
        drop(out);
        if done < m.bytes {
            return Err(Some("la descarga se cortó: Reintentar sigue desde donde quedó".into()));
        }
        if hex(&hash.finalize()) != m.sha256 {
            let _ = std::fs::remove_file(&part);
            return Err(None);
        }
        std::fs::rename(&part, self.dir.join(m.file)).map_err(|e| Some(explain_io(&e)))?;
        let _ = std::fs::write(sidecar(&self.dir, m), m.sha256);
        Ok(())
    }

    fn progress(&self, i: usize, done: u64, n: u64) {
        {
            let mut st = self.lock();
            st.have[i] = Have::Downloading { done };
            st.received += n;
            let (now, got) = (Instant::now(), st.received);
            st.samples.push_back((now, got));
            while st.samples.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(5)) {
                st.samples.pop_front();
            }
        }
        self.changed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_lama_and_every_upscale_auto_picks() {
        assert_eq!(MODELS[LAMA].file, "manga-lama-f16.safetensors");
        let ids: Vec<&str> = upscales().map(|i| MODELS[i].id).collect();
        for s in [2, 4] {
            for h in [1200, 1300, 1400, 1500, 1600, 1920, 2048] {
                assert!(ids.contains(&format!("mangajanai-v1-{s}x-{h}p").as_str()));
            }
            assert!(ids.contains(&colour_upscale(s)));
            assert_eq!(colour_upscale(s), format!("illustrationjanai-v3-detail-{s}x"));
        }
        for (i, a) in MODELS.iter().enumerate() {
            assert_eq!(a.sha256.len(), 64);
            assert!(a.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            assert!(MODELS[i + 1..].iter().all(|b| b.file != a.file && b.id != a.id));
        }
        assert_eq!(MODELS[TEXTMASK].file, "manga-text-mask-shin3.onnx");
        assert_eq!(total_bytes(), 101_904_726 + 30_821_715 + 7 * MJ2 + 7 * MJ4 + 16_198_963 + 16_160_075);
    }

    #[test]
    fn the_old_mask_model_leaves() {
        let d = std::env::temp_dir().join(format!("capikoma-old-models-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in OLD_FILES.iter().chain([&MODELS[TEXTMASK].file, &MODELS[LAMA].file]) {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        forget_old_files(&d);
        assert!(OLD_FILES.iter().all(|f| !d.join(f).exists()));
        assert!(d.join(MODELS[TEXTMASK].file).exists() && d.join(MODELS[LAMA].file).exists());
        forget_old_files(&d);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn resume_math() {
        assert_eq!(resume_from(0, 100), 0);
        assert_eq!(resume_from(40, 100), 40);
        // a part as long as the file or longer: over
        assert_eq!(resume_from(100, 100), 0);
        assert_eq!(resume_from(140, 100), 0);
        assert_eq!(body_starts_at(206, Some("bytes 40-99/100"), 40), 40);
        // the server ignored the range, or answered another one: from 0
        assert_eq!(body_starts_at(200, None, 40), 0);
        assert_eq!(body_starts_at(206, Some("bytes 0-99/100"), 40), 0);
        assert_eq!(body_starts_at(206, None, 40), 0);
        assert_eq!(body_starts_at(200, None, 0), 0);
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("capikoma-models-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn look_and_verify() {
        let d = tmp("look");
        let m = &MODELS[1];
        assert_eq!(look(&d, m), Have::Missing { part: 0 });
        std::fs::write(d.join(format!(".{}.part", m.file)), vec![0u8; 1000]).unwrap();
        assert_eq!(look(&d, m), Have::Missing { part: 1000 });
        // the right size: here at once, hash checked later; wrong bytes: deleted by the check
        std::fs::File::create(d.join(m.file)).unwrap().set_len(m.bytes).unwrap();
        assert_eq!(look(&d, m), Have::Present);
        assert_eq!(verify(&d, m), Have::Missing { part: 1000 });
        assert!(!d.join(m.file).exists());
        // another size is not this release's file
        std::fs::write(d.join(m.file), b"short").unwrap();
        assert_eq!(look(&d, m), Have::Missing { part: 1000 });
        assert!(!d.join(m.file).exists());
        // a sidecar with the hash: ready without hashing
        std::fs::File::create(d.join(m.file)).unwrap().set_len(m.bytes).unwrap();
        std::fs::write(d.join(format!("{}.sha256", m.file)), m.sha256).unwrap();
        assert_eq!(look(&d, m), Have::Ready);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn capishots_own_files_are_linked_in() {
        let (theirs, ours) = (tmp("theirs"), tmp("ours"));
        let m = &MODELS[2];
        std::fs::File::create(theirs.join(m.file)).unwrap().set_len(m.bytes).unwrap();
        std::fs::write(theirs.join(MODELS[3].file), b"another size").unwrap();
        adopt(&theirs, &ours);
        assert_eq!(look(&ours, m), Have::Present);
        assert!(theirs.join(m.file).exists(), "Capishot keeps its file");
        assert!(!ours.join(MODELS[3].file).exists());
        let _ = (std::fs::remove_dir_all(theirs), std::fs::remove_dir_all(ours));
    }

    #[test]
    fn snapshot_sums_and_time_left() {
        let mut have: Vec<Have> = MODELS.iter().map(|_| Have::Ready).collect();
        let sizes: Vec<u64> = MODELS.iter().map(|m| m.bytes).collect();
        let s = Snapshot { have: have.clone(), sizes: sizes.clone(), speed: 0.0 };
        assert!(s.all_here() && !s.busy() && s.eta_secs().is_none());
        assert_eq!(s.done_bytes(), total_bytes());
        have[0] = Have::Downloading { done: 1_904_726 };
        have[1] = Have::Queued { part: 0 };
        let s = Snapshot { have, sizes, speed: 1_000_000.0 };
        assert!(!s.all_here() && s.busy());
        assert_eq!(total_bytes() - s.done_bytes(), 100_000_000 + MODELS[TEXTMASK].bytes);
        assert_eq!(s.eta_secs().map(|e| e.round() as u64), Some((100_000_000 + MODELS[TEXTMASK].bytes).div_ceil(1_000_000)));
    }

    /// A stand-in for the models' bucket: Range requests honoured; `a.bin`'s first answer cut half-way, `b.bin`'s first
    /// one damaged (the right length, other bytes), `c.bin` missing (404). The requests' Range headers are kept.
    fn bucket(files: Vec<(&'static str, Vec<u8>)>) -> (String, std::sync::Arc<Mutex<Vec<String>>>) {
        use std::io::BufRead;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/models/", l.local_addr().unwrap());
        let log = std::sync::Arc::new(Mutex::new(vec![]));
        let seen = log.clone();
        std::thread::spawn(move || {
            let mut served: Vec<&str> = vec![];
            for mut s in l.incoming().flatten() {
                let mut r = std::io::BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let mut range = None;
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = v.trim().trim_end_matches('-').parse::<usize>().ok();
                    }
                    if h.trim().is_empty() {
                        break;
                    }
                }
                let name = line.split(' ').nth(1).unwrap_or("").trim_start_matches("/models/").to_string();
                seen.lock().unwrap().push(format!("{name} {}", range.map_or("-".into(), |r| r.to_string())));
                let Some((n, body)) = files.iter().find(|(n, _)| *n == name) else {
                    let _ = write!(s, "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
                    continue;
                };
                let first = !served.contains(n);
                served.push(n);
                let from = range.unwrap_or(0);
                let mut body = body[from..].to_vec();
                if from > 0 {
                    let _ = write!(s, "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {from}-{}/{}\r\n", from + body.len() - 1, from + body.len());
                } else {
                    let _ = write!(s, "HTTP/1.1 200 OK\r\n");
                }
                let _ = write!(s, "content-length: {}\r\nconnection: close\r\n\r\n", body.len());
                if first && *n == "b.bin" {
                    body.iter_mut().for_each(|b| *b ^= 0x5a);
                }
                if first && *n == "a.bin" {
                    let _ = s.write_all(&body[..body.len() / 2]);
                    continue; // (dropped: the connection closes short)
                }
                let _ = s.write_all(&body);
            }
        });
        (url, log)
    }

    #[test]
    fn downloads_resume_and_a_damaged_file_comes_again() {
        let bytes = |seed: u8, n: usize| (0..n).map(|i| (i as u8).wrapping_mul(seed).wrapping_add(seed)).collect::<Vec<u8>>();
        let (a, b, c) = (bytes(3, 300_000), bytes(7, 200_000), bytes(9, 1000));
        let sha = |v: &[u8]| -> &'static str { Box::leak(hex(&Sha256::digest(v)).into_boxed_str()) };
        let list: &'static [Model] = Box::leak(Box::new([
            Model { id: "a", name: "A", file: "a.bin", bytes: a.len() as u64, sha256: sha(&a) },
            Model { id: "b", name: "B", file: "b.bin", bytes: b.len() as u64, sha256: sha(&b) },
            Model { id: "c", name: "C", file: "c.bin", bytes: c.len() as u64, sha256: sha(&c) },
        ]));
        let d = tmp("download");
        let (url, log) = bucket(vec![("a.bin", a.clone()), ("b.bin", b.clone())]);
        let store: &'static Store = Box::leak(Box::new(Store::with(d.clone(), url, list)));
        // a: cut half-way, kept; b: damaged, fetched again at once and right; c: not on the server
        assert_eq!(store.wait(&[0], |_| {}).unwrap_err(), "A: la descarga se cortó: Reintentar sigue desde donde quedó");
        assert_eq!(store.have(0), Have::Failed { why: "la descarga se cortó: Reintentar sigue desde donde quedó".into(), part: 150_000 });
        store.wait(&[1], |_| {}).unwrap();
        assert_eq!(std::fs::read(d.join("b.bin")).unwrap(), b);
        assert!(store.wait(&[2], |_| {}).unwrap_err().contains("404"));
        // Reintentar: a goes on from its 150 000 bytes
        store.get_all();
        let r = store.wait(&[0, 1], |_| {});
        assert_eq!(r, Ok(()));
        assert_eq!(std::fs::read(d.join("a.bin")).unwrap(), a);
        assert_eq!(std::fs::read_to_string(d.join("a.bin.sha256")).unwrap(), list[0].sha256);
        assert!(!d.join(".a.bin.part").exists());
        let log = log.lock().unwrap().clone();
        assert_eq!(log.iter().filter(|l| l.starts_with("a.bin")).cloned().collect::<Vec<_>>(), ["a.bin -", "a.bin 150000"]);
        assert_eq!(log.iter().filter(|l| l.starts_with("b.bin")).count(), 2);
        // the next start: both ready from their sidecars, no hashing, c still missing (the gate stays shut)
        let again = Store::with(d.clone(), "http://127.0.0.1:9/".into(), list);
        let s = again.snapshot();
        assert_eq!(s.have[..2], [Have::Ready, Have::Ready]);
        assert!(!s.all_here());
        let _ = std::fs::remove_dir_all(d);
    }
}
