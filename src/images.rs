//! Image views for the browser and the AI: downscaled previews (cached on disk), crops in raw px and
//! the mask overlay. Upscaled pages are 3–20k px tall, far too big to ship whole to a browser or a model.

use crate::library::{mtime, ms, Page};
use anyhow::{anyhow, Result};
use image::{imageops::FilterType, DynamicImage, ImageFormat};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

pub fn open(path: &Path) -> Result<DynamicImage> {
    let bytes = std::fs::read(path)?;
    let fmt = image::guess_format(&bytes).or_else(|_| ImageFormat::from_path(path))?;
    decode(&bytes, fmt)
}

/// A picture decoded with room for the biggest page: the image crate stops at 512 MB by default, and a spread upscaled
/// by 4 (Fire Punch p065-066, 13800 x 9900, 546 MB as RGBA) answered "Memory limit exceeded" in every view.
pub fn decode(bytes: &[u8], fmt: ImageFormat) -> Result<DynamicImage> {
    let mut r = image::ImageReader::with_format(Cursor::new(bytes), fmt);
    let mut lim = image::Limits::default();
    lim.max_alloc = Some(4 << 30);
    r.limits(lim);
    Ok(r.decode()?)
}

/// The most pixels a page uploaded may have: a strip of 800 by 40000 is 32 million, a spread upscaled by 4, 200.
pub const UPLOAD_MAX_PIXELS: u64 = 400_000_000;

/// A page as it is uploaded (JPG, PNG or WebP, by its first bytes): whole and of a size a page can have, read from its
/// header and its end, never decoded. -> its size, or why it's refused, for the person (a file cut short by a copy or a
/// download that stopped is the usual damage; one that isn't an image at all is refused before this).
pub fn upload_ok(body: &[u8]) -> std::result::Result<(u32, u32), String> {
    const BROKEN: &str = "La imagen está dañada y no se puede leer. Vuelve a exportarla o descárgala de nuevo.";
    const CUT: &str = "La imagen está incompleta: el archivo se cortó al copiarlo o descargarlo. Consíguelo de nuevo.";
    let (w, h) = image::ImageReader::new(Cursor::new(body)).with_guessed_format().ok().and_then(|r| r.into_dimensions().ok()).ok_or(BROKEN)?;
    if w == 0 || h == 0 {
        return Err(BROKEN.into());
    }
    if u64::from(w) * u64::from(h) > UPLOAD_MAX_PIXELS {
        return Err(format!("La imagen mide {w} por {h} píxeles: es demasiado grande para una página (hasta {} millones de píxeles). Divídela en varias páginas.", UPLOAD_MAX_PIXELS / 1_000_000));
    }
    let tail = &body[body.len().saturating_sub(64 * 1024)..];
    let has = |mark: &[u8]| tail.windows(mark.len()).any(|w| w == mark);
    let whole = if body.starts_with(&[0xFF, 0xD8]) {
        // (its end mark: some cameras write a little after it)
        has(&[0xFF, 0xD9])
    } else if body.starts_with(b"\x89PNG") {
        has(b"IEND")
    } else if body.len() >= 12 && &body[..4] == b"RIFF" {
        // (the size it says it has is there)
        u64::from(u32::from_le_bytes([body[4], body[5], body[6], body[7]])) + 8 <= body.len() as u64 + 1
    } else {
        true
    };
    if !whole {
        return Err(CUT.into());
    }
    Ok((w, h))
}

pub fn jpeg(img: &DynamicImage, quality: u8) -> Result<Vec<u8>> {
    let mut out = Cursor::new(vec![]);
    let rgb = img.to_rgb8();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode_image(&rgb)?;
    Ok(out.into_inner())
}

/// `<cache>/<project>/<chapter>/<page>/<layer>-<width>-<source mtime>.jpg`: one small folder per page, so
/// replacing an outdated preview never has to scan the whole cache.
fn preview_path(cache_dir: &Path, page: &Page, layer: &str, width: u32, src: &Path) -> PathBuf {
    cache_dir.join(&page.project).join(&page.chapter).join(&page.page).join(format!("{layer}-{width}-{}.jpg", ms(mtime(src))))
}

/// The preview of a layer is already on disk (or the layer does not exist): nothing to build.
pub fn preview_cached(cache_dir: &Path, page: &Page, layer: &str, width: u32) -> bool {
    match page.layer(layer) {
        Some(src) => preview_path(cache_dir, page, layer, width, &src).exists(),
        None => true,
    }
}

/// Keys being built right now: a second request for the same preview waits for the first instead of decoding
/// the same 15 MB PNG again (the browser and the warmer often ask at the same time).
static BUILDING: (Mutex<Vec<String>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

struct Building(String);
impl Building {
    fn claim(key: &str) -> Building {
        let mut v = BUILDING.0.lock().unwrap();
        while v.iter().any(|k| k == key) {
            v = BUILDING.1.wait(v).unwrap();
        }
        v.push(key.to_string());
        Building(key.to_string())
    }
}
impl Drop for Building {
    fn drop(&mut self) {
        BUILDING.0.lock().unwrap().retain(|k| *k != self.0);
        BUILDING.1.notify_all();
    }
}

/// The last full view decoded for a crop: a page's fragments are asked one after another (often by several PCs).
static LAST: Mutex<Option<(std::path::PathBuf, std::time::SystemTime, std::sync::Arc<DynamicImage>)>> = Mutex::new(None);

/// A region of a layer at full size, as PNG (or JPEG quality 95).
pub fn crop(page: &Page, layer: &str, x: u32, y: u32, w: u32, h: u32, as_jpeg: bool, veil: Option<&[f64]>) -> Result<Vec<u8>> {
    let src = page.layer(layer).ok_or_else(|| anyhow!("{layer} does not exist for {}", page.key()))?;
    let mtime = std::fs::metadata(&src)?.modified()?;
    let img = {
        let mut last = LAST.lock().unwrap();
        match last.as_ref().filter(|(p, m, _)| *p == src && *m == mtime) {
            Some((_, _, i)) => i.clone(),
            None => {
                let i = std::sync::Arc::new(open(&src)?);
                *last = Some((src.clone(), mtime, i.clone()));
                i
            }
        }
    };
    let (iw, ih) = (img.width(), img.height());
    if x >= iw || y >= ih {
        return Err(anyhow!("the crop is outside the {iw}x{ih} page"));
    }
    let mut part = img.crop_imm(x, y, w.min(iw - x), h.min(ih - y));
    if let Some(v) = veil {
        part = veil_off(&part, v, x, y);
    }
    if as_jpeg {
        return jpeg(&DynamicImage::ImageRgb8(part.to_rgb8()), 95);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    part.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// A crop (at `ox`, `oy` on the page) with the white of a see-through balloon or box taken off where it lies: `v` is
/// `a, b, x0, y0, x1, y1` (a box's inside, inclusive) or `a, b, cx, cy, rx, ry, deg` (a balloon's, page px), each pixel there
/// read = a + b * drawing (page.py's veil_on undoes this). Any other shape: the crop as it is.
pub fn veil_off(img: &DynamicImage, v: &[f64], ox: u32, oy: u32) -> DynamicImage {
    if v.len() < 6 || v[1] <= 0.0 {
        return img.clone();
    }
    let (a, b) = (v[0], v[1]);
    let inside: Box<dyn Fn(f64, f64) -> bool> = match v.len() {
        6 => {
            let (x0, y0, x1, y1) = (v[2], v[3], v[4], v[5]);
            Box::new(move |x, y| x >= x0 && x <= x1 && y >= y0 && y <= y1)
        }
        7 => {
            let (cx, cy, rx, ry, (s, c)) = (v[2], v[3], v[4], v[5], v[6].to_radians().sin_cos());
            Box::new(move |x, y| {
                let (dx, dy) = (x - cx, y - cy);
                let (u, w) = ((dx * c + dy * s) / rx, (-dx * s + dy * c) / ry);
                u * u + w * w <= 1.0
            })
        }
        _ => return img.clone(),
    };
    let mut out = img.to_rgb8();
    for (x, y, p) in out.enumerate_pixels_mut() {
        if inside((x + ox) as f64, (y + oy) as f64) {
            for c in p.0.iter_mut() {
                *c = ((*c as f64 - a) / b).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    DynamicImage::ImageRgb8(out)
}

/// The fixed widths of the small previews (covers, the page grid, the rail): a smaller request snaps up to the
/// nearest, and all of them are made from one decode (`thumbs`), in the background whenever a page's image changes
/// (warm.rs), so a cover never waits on decoding a 15 MB PNG.
pub const THUMBS: [u32; 4] = [64, 160, 320, 480];

/// The width a request is served at: the nearest fixed small size up to 480, the asked one above (0 = original).
pub fn snap(width: u32) -> u32 {
    match width {
        0 => 0,
        w => THUMBS.iter().copied().find(|&t| t >= w).unwrap_or(w),
    }
}

/// The version of a preview (its source's mtime): what its ETag carries.
pub fn preview_tag(page: &Page, layer: &str, width: u32) -> Option<String> {
    page.layer(layer).map(|src| format!("{layer}-{}-{}", snap(width), ms(mtime(&src))))
}

/// Writes one preview, dropping the older versions of the same view.
fn store(cache_dir: &Path, page: &Page, layer: &str, width: u32, src: &Path, bytes: &[u8]) -> Result<()> {
    let cached = preview_path(cache_dir, page, layer, width, src);
    let dir = cached.parent().unwrap_or(cache_dir);
    std::fs::create_dir_all(dir)?;
    let prefix = format!("{layer}-{width}-");
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy().starts_with(&prefix) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    crate::store::write_atomic(&cached, bytes)
}

/// Every small preview of a layer is on disk (or the layer does not exist).
pub fn thumbs_cached(cache_dir: &Path, page: &Page, layer: &str) -> bool {
    THUMBS.iter().all(|&w| preview_cached(cache_dir, page, layer, w))
}

/// All the small previews of a layer from one decode, each one scaled down from the next bigger (box-averaged:
/// several times faster than a filtered resize of the whole page and as sharp at these sizes).
pub fn thumbs(cache_dir: &Path, page: &Page, layer: &str) -> Result<()> {
    let src = page.layer(layer).ok_or_else(|| anyhow!("{layer} does not exist for {}", page.key()))?;
    let _claim = Building::claim(&format!("{}/{layer}/thumbs", page.key()));
    if THUMBS.iter().all(|&w| preview_path(cache_dir, page, layer, w, &src).exists()) {
        return Ok(());
    }
    let mut img = open(&src)?;
    for &w in THUMBS.iter().rev() {
        if img.width() > w {
            img = img.thumbnail(w, u32::MAX);
        }
        store(cache_dir, page, layer, w, &src, &jpeg(&img, 80)?)?;
    }
    Ok(())
}

/// A layer resized to `width` px (0 = original; up to 480 snapped to a `THUMBS` size), cached under
/// `<root>/.capikoma/cache`.
pub fn preview(cache_dir: &Path, page: &Page, layer: &str, width: u32) -> Result<(Vec<u8>, &'static str)> {
    let src = page.layer(layer).ok_or_else(|| anyhow!("{layer} does not exist for {}", page.key()))?;
    if width == 0 {
        let mime = match src.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
            "png" => "image/png",
            "webp" => "image/webp",
            _ => "image/jpeg",
        };
        return Ok((std::fs::read(&src)?, mime));
    }
    let width = snap(width);
    let cached = preview_path(cache_dir, page, layer, width, &src);
    if let Ok(b) = std::fs::read(&cached) {
        return Ok((b, "image/jpeg"));
    }
    if THUMBS.contains(&width) {
        thumbs(cache_dir, page, layer)?;
        return Ok((std::fs::read(&cached)?, "image/jpeg"));
    }
    let key = cached.to_string_lossy().to_string();
    let _claim = Building::claim(&key);
    if let Ok(b) = std::fs::read(&cached) {
        return Ok((b, "image/jpeg"));
    }
    let img = open(&src)?;
    // Three channels are enough for a preview and resize a quarter faster.
    let img = if img.color().has_alpha() { DynamicImage::ImageRgb8(img.to_rgb8()) } else { img };
    let img = if img.width() > width { img.resize(width, u32::MAX, FilterType::Triangle) } else { img };
    let bytes = jpeg(&img, 85)?;
    let _ = store(cache_dir, page, layer, width, &src, &bytes);
    Ok((bytes, "image/jpeg"))
}

/// Signatures already worked out: path -> (mtime, length, signature). A render is hashed once, not on every page
/// request.
static SIGS: Mutex<Option<std::collections::HashMap<PathBuf, (std::time::SystemTime, u64, String)>>> = Mutex::new(None);

/// A short signature of the pixels a view file shows: for a PNG its header and image data (the other chunks, like
/// the resolution, left out), any other file whole. Every save renders the views again, but a save that touched
/// only texts renders the same clean view: the same signature, and the browser keeps the picture it has under the
/// texts instead of downloading and swapping it.
pub fn view_sig(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let meta = std::fs::metadata(path).ok()?;
    let (when, len) = (meta.modified().ok()?, meta.len());
    if let Some((_, _, s)) = SIGS.lock().unwrap().get_or_insert_with(Default::default).get(path).filter(|(m, l, _)| *m == when && *l == len) {
        return Some(s.clone());
    }
    let bytes = std::fs::read(path).ok()?;
    let mut h = Sha256::new();
    match png_pixels(&bytes) {
        Some(parts) => parts.into_iter().for_each(|p| h.update(p)),
        None => h.update(&bytes),
    }
    let sig: String = h.finalize()[..12].iter().map(|b| format!("{b:02x}")).collect();
    let mut sigs = SIGS.lock().unwrap();
    let map = sigs.get_or_insert_with(Default::default);
    // a long-running server sees every page: the oldest knowledge goes rather than growing without end
    if map.len() > 20_000 {
        map.clear();
    }
    map.insert(path.to_path_buf(), (when, len, sig.clone()));
    Some(sig)
}

/// A PNG's IHDR and IDAT chunk data (size, format and the compressed pixels), or None when it isn't a PNG.
fn png_pixels(b: &[u8]) -> Option<Vec<&[u8]>> {
    if b.len() < 8 || &b[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut out, mut i) = (vec![], 8);
    while i + 8 <= b.len() {
        let n = u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
        let kind = &b[i + 4..i + 8];
        let data = b.get(i + 8..i + 8 + n)?;
        if kind == b"IHDR" || kind == b"IDAT" {
            out.push(kind);
            out.push(data);
        }
        if kind == b"IEND" {
            break;
        }
        i += 12 + n;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_upload_is_whole_and_of_a_pages_size() {
        let page = |w: u32, h: u32, f: ImageFormat| {
            let mut out = Cursor::new(vec![]);
            image::RgbImage::from_pixel(w, h, image::Rgb([200, 200, 200])).write_to(&mut out, f).unwrap();
            out.into_inner()
        };
        for f in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let whole = page(64, 96, f);
            assert_eq!(super::upload_ok(&whole), Ok((64, 96)), "{f:?}");
            // (cut short, as a copy that stopped leaves it: its start is fine, its end isn't there)
            let cut = &whole[..whole.len() * 2 / 3];
            let e = super::upload_ok(cut).unwrap_err();
            assert!(e.starts_with("La imagen está incompleta") || e.starts_with("La imagen está dañada"), "{f:?}: {e}");
            // (only its first bytes: nothing to read a size from)
            assert!(super::upload_ok(&whole[..6]).unwrap_err().starts_with("La imagen está dañada"), "{f:?}");
        }
        // (a tall page and a strip are pages; a JPG with a little after its end mark too)
        assert_eq!(super::upload_ok(&page(800, 8000, ImageFormat::Png)), Ok((800, 8000)));
        let mut trailing = page(64, 96, ImageFormat::Jpeg);
        trailing.extend_from_slice(&[0, 0, 0, 0]);
        assert_eq!(super::upload_ok(&trailing), Ok((64, 96)));
        // (a size no page has: said with its numbers; a PNG's header is enough to know it)
        let mut huge = page(8, 8, ImageFormat::Png);
        huge[16..20].copy_from_slice(&30_000u32.to_be_bytes());
        huge[20..24].copy_from_slice(&30_000u32.to_be_bytes());
        let mut crc = flate2::Crc::new();
        crc.update(&huge[12..29]);
        huge[29..33].copy_from_slice(&crc.sum().to_be_bytes());
        let e = super::upload_ok(&huge).unwrap_err();
        assert!(e.starts_with("La imagen mide 30000 por 30000 píxeles") && e.contains("400 millones"), "{e}");
    }

    #[test]
    fn a_veil_comes_off_inside_its_place_only() {
        let mut im = image::RgbImage::from_pixel(10, 10, image::Rgb([200, 200, 200]));
        im.put_pixel(9, 9, image::Rgb([10, 10, 10]));
        let img = DynamicImage::ImageRgb8(im);
        let got = super::veil_off(&img, &[190.0, 0.25, 100.0, 100.0, 104.0, 104.0], 100, 100).to_rgb8();
        assert_eq!(got.get_pixel(2, 2).0, [40, 40, 40], "(200 - 190) / 0.25");
        assert_eq!(got.get_pixel(5, 5).0, [200, 200, 200], "past the box");
        let round = super::veil_off(&img, &[190.0, 0.25, 105.0, 105.0, 2.0, 2.0, 0.0], 100, 100).to_rgb8();
        assert_eq!(round.get_pixel(5, 5).0, [40, 40, 40]);
        assert_eq!(round.get_pixel(1, 1).0, [200, 200, 200]);
    }

    use super::*;

    /// A PNG of `w`x1 grey pixels of `v`, with an extra chunk (a resolution, a comment) when `extra` is given.
    fn png(w: u32, v: u8, extra: Option<&[u8]>) -> Vec<u8> {
        let mut out = Cursor::new(vec![]);
        DynamicImage::ImageLuma8(image::GrayImage::from_pixel(w, 1, image::Luma([v]))).write_to(&mut out, ImageFormat::Png).unwrap();
        let mut b = out.into_inner();
        if let Some(text) = extra {
            // right after IHDR (8 signature + 25 IHDR); the CRC isn't checked by the signature
            let mut chunk = (text.len() as u32).to_be_bytes().to_vec();
            chunk.extend(b"tEXt");
            chunk.extend(text);
            chunk.extend([0, 0, 0, 0]);
            b.splice(33..33, chunk);
        }
        b
    }

    #[test]
    fn view_sig_follows_the_pixels_only() {
        let dir = std::env::temp_dir().join(format!("capikoma-view-sig-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.png"), dir.join("b.png"));
        std::fs::write(&a, png(8, 200, None)).unwrap();
        std::fs::write(&b, png(8, 200, Some(b"Comment\0rendered again"))).unwrap();
        // the same pixels rendered again, with other metadata: the same signature
        assert_eq!(view_sig(&a), view_sig(&b));
        assert!(view_sig(&a).is_some_and(|s| s.len() == 24));
        // other pixels, another size: another one (and the file written again is read again)
        std::fs::write(&b, png(8, 201, None)).unwrap();
        std::fs::File::options().write(true).open(&b).unwrap().set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1)).unwrap();
        assert_ne!(view_sig(&a), view_sig(&b));
        std::fs::write(&b, png(9, 200, None)).unwrap();
        assert_ne!(view_sig(&a), view_sig(&b));
        // not a PNG: the whole file; nothing there: none
        let j = dir.join("c.jpg");
        std::fs::write(&j, b"not a png").unwrap();
        assert!(view_sig(&j).is_some());
        assert_eq!(view_sig(&dir.join("missing.png")), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn small_previews_snap_to_fixed_widths_from_one_decode() {
        assert_eq!([snap(0), snap(1), snap(48), snap(64), snap(65), snap(240), snap(360), snap(480), snap(481), snap(2000)], [0, 64, 64, 64, 160, 320, 480, 480, 481, 2000]);
        let dir = std::env::temp_dir().join(format!("capikoma-thumbs-{}", std::process::id()));
        let page = Page { project: "w".into(), chapter: "c1".into(), page: "p001".into(), dir: dir.join("w") };
        std::fs::create_dir_all(dir.join("w/raw/c1")).unwrap();
        DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(1000, 1500, image::Rgba([10, 20, 30, 255]))).save(dir.join("w/raw/c1/p001.png")).unwrap();
        let cache = dir.join("cache");
        assert!(!thumbs_cached(&cache, &page, "raw"));
        // a cover asked at 360 px: every small size is there after it, at its own width
        let (b, mime) = preview(&cache, &page, "raw", 360).unwrap();
        assert_eq!((mime, image::load_from_memory(&b).unwrap().width()), ("image/jpeg", 480));
        assert!(thumbs_cached(&cache, &page, "raw"));
        for w in THUMBS {
            let img = image::open(preview_path(&cache, &page, "raw", w, &page.raw().unwrap())).unwrap();
            assert_eq!((img.width(), img.height()), (w, w * 3 / 2));
        }
        assert_eq!(preview_tag(&page, "raw", 48).unwrap().split('-').take(2).collect::<Vec<_>>(), ["raw", "64"]);
        assert_eq!(preview_tag(&page, "clean", 48), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
