//! A raw's real size: pages made from a PDF are often a small image enlarged with pixel blocks (the owner's Superman:
//! 902 x 1233 at 2957 x 4046, 3.28 times), and an upscale model takes those blocks for detail and copies them.
//! [`detect`] finds the blocks; it only informs and pre-marks an option, it never changes a page.
//!
//! Two steps. The block's period is a peak in the spectrum of the column and row differences, but so is a screentone's,
//! at 60 to 280 times the median, and JPEG's grid. So each candidate is then tried: the image cut in cells of that period,
//! each cell replaced by its mean, against the same cells half a period off. A grid of blocks is piecewise flat and only
//! its own phase fits; a tone, or line art, fits either about as well. That has to hold in most of the page's tiles with
//! ink (a tone is only where it's laid, a line never falls on its grid). Measured on every raw of the library (711: 39
//! Superman, the rest manga with tones): Superman's median tile is 0.25 to 0.46, nothing else's under 0.65.
//!
//! It costs about half a second of one core per page (decoding the raw is most of it), so it never runs where a request
//! waits on it unless that request asked for it: `real_size` is cached beside the page, keyed by the raw's size and date,
//! one at a time and on a blocking thread (`cached_or_detect`).

use crate::library::Page;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// What was found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealSize {
    /// The blocks' period, across and down, in the image's px.
    pub period: [f64; 2],
    /// The image before it was enlarged.
    pub size: [u32; 2],
    /// How many times it was enlarged (the image's width over `size`'s).
    pub factor: f64,
    /// 0 to 1: how much of the page's ink falls on the grid. What says "found" is `PASS_*`: anything here is already sure.
    pub confidence: f64,
}

/// A tile's cells at their best phase against half a period off: the median and the 80th percentile of the tiles
/// have to be under these. Superman's worst: 0.46 and 0.50; the best of everything else: 0.65 and 0.84.
const PASS_MEDIAN: f64 = 0.55;
const PASS_P80: f64 = 0.62;
/// A real peak: this many times the spectrum's median on each axis.
const PEAK_MIN: f64 = 12.0;
/// Below this an enlargement isn't blocks that can be told (nor worth undoing); above it, not a picture.
const PERIOD_MIN: f64 = 1.75;
const PERIOD_MAX: f64 = 12.0;
/// The two axes' periods apart at most by this share.
const SQUARE: f64 = 0.015;
/// JPEG's own grid: a badly compressed page really is 8 x 8 blocks, and that's no enlargement.
const JPEG_GRID: f64 = 0.1;
const TILE: usize = 200;
/// A tile with ink: its mean difference across plus down at least this (0 to 255).
const INK: f64 = 6.0;
const MAX_TILES: usize = 40;
const MIN_TILES: usize = 8;
const MIN_REAL_SIDE: u32 = 150;
const PEAKS: usize = 4;

/// The mean absolute difference between neighbours along `across` (columns) or down (rows).
fn differences(g: &[u8], w: usize, h: usize, across: bool) -> Vec<f32> {
    if across {
        let mut out = vec![0u64; w - 1];
        for row in g.chunks_exact(w) {
            for (o, p) in out.iter_mut().zip(row.windows(2)) {
                *o += u64::from(p[0].abs_diff(p[1]));
            }
        }
        out.iter().map(|v| *v as f32 / h as f32).collect()
    } else {
        let mut out = vec![0u64; h - 1];
        for (o, y) in out.iter_mut().zip(0..h - 1) {
            let (a, b) = (&g[y * w..(y + 1) * w], &g[(y + 1) * w..(y + 2) * w]);
            *o = a.iter().zip(b).map(|(x, y)| u64::from(x.abs_diff(*y))).sum();
        }
        out.iter().map(|v| *v as f32 / w as f32).collect()
    }
}

/// `p` less its slow trend (a Gaussian of 9 px), under a Hann window.
fn prepared(p: &[f32]) -> Vec<f32> {
    const SIGMA: f32 = 9.0;
    const R: isize = 27;
    let kernel: Vec<f32> = (-R..=R).map(|i| (-(i as f32 * i as f32) / (2.0 * SIGMA * SIGMA)).exp()).collect();
    let sum: f32 = kernel.iter().sum();
    let n = p.len();
    (0..n)
        .map(|i| {
            let trend: f32 = kernel.iter().enumerate().map(|(k, v)| v * p[(i as isize + k as isize - R).clamp(0, n as isize - 1) as usize]).sum::<f32>() / sum;
            let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n as f32 - 1.0)).cos();
            (p[i] - trend) * hann
        })
        .collect()
}

/// `|DFT|` of `p` at `f` cycles per px.
fn magnitude(p: &[f32], f: f64) -> f64 {
    // (the sines by rotation: no table, and double precision holds them over a page)
    let (s, c) = (2.0 * std::f64::consts::PI * f).sin_cos();
    let (mut re, mut im, mut x, mut y) = (0.0f64, 0.0f64, 1.0f64, 0.0f64);
    for v in p {
        re += x * f64::from(*v);
        im -= y * f64::from(*v);
        (x, y) = (x * c - y * s, x * s + y * c);
    }
    re.hypot(im)
}

/// The spectrum's strongest peaks between the periods we look for, strongest first: (period, times the median).
fn peaks(profile: &[f32]) -> Vec<(f64, f64)> {
    let n = profile.len();
    if n < 256 {
        return vec![];
    }
    let p = prepared(profile);
    let first = (n as f64 / PERIOD_MAX).ceil() as usize;
    let last = n / 2;
    let spectrum: Vec<f64> = (first..=last).map(|k| magnitude(&p, k as f64 / n as f64)).collect();
    let mut sorted = spectrum.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2].max(1e-9);
    let mut order: Vec<usize> = (0..spectrum.len()).collect();
    order.sort_by(|a, b| spectrum[*b].total_cmp(&spectrum[*a]));
    let mut out: Vec<(f64, f64)> = vec![];
    let mut taken: Vec<usize> = vec![];
    for i in order {
        // (a peak's own skirt isn't another peak)
        if taken.iter().any(|t| t.abs_diff(i) * 400 < n) {
            continue;
        }
        taken.push(i);
        // (between the bins: the period to a few px over the page)
        let k = (first + i) as f64;
        let best = (-10..=10).map(|d| k + f64::from(d) * 0.1).max_by(|a, b| magnitude(&p, a / n as f64).total_cmp(&magnitude(&p, b / n as f64))).unwrap_or(k);
        out.push((n as f64 / best, spectrum[i] / median));
        if out.len() == PEAKS {
            break;
        }
    }
    out
}

/// One tile, as bytes, by rows.
struct Tile(Vec<u8>);

/// The tiles with ink, evenly over the page.
fn tiles(g: &[u8], w: usize, h: usize) -> Vec<Tile> {
    let mut all = vec![];
    for y in (0..h.saturating_sub(TILE - 1)).step_by(TILE) {
        for x in (0..w.saturating_sub(TILE - 1)).step_by(TILE) {
            let row = |r: usize| &g[(y + r) * w + x..(y + r) * w + x + TILE];
            let (mut across, mut down) = (0u64, 0u64);
            for r in 0..TILE {
                across += row(r).windows(2).map(|p| u64::from(p[0].abs_diff(p[1]))).sum::<u64>();
                if r + 1 < TILE {
                    down += row(r).iter().zip(row(r + 1)).map(|(a, b)| u64::from(a.abs_diff(*b))).sum::<u64>();
                }
            }
            let cells = (TILE * (TILE - 1)) as f64;
            if (across + down) as f64 / cells > INK {
                all.push((x, y));
            }
        }
    }
    let n = all.len();
    let count = n.min(MAX_TILES);
    (0..count)
        .map(|i| {
            let (x, y) = all[if count < 2 { 0 } else { i * (n - 1) / (count - 1) }];
            Tile((0..TILE).flat_map(|r| g[(y + r) * w + x..(y + r) * w + x + TILE].iter().copied()).collect())
        })
        .collect()
}

fn cell_of(len: usize, period: f64, phase: f64) -> (Vec<usize>, usize) {
    let v: Vec<usize> = (0..len).map(|i| ((i as f64 + phase) / period).floor() as usize).collect();
    let first = v[0];
    let v: Vec<usize> = v.into_iter().map(|c| c - first).collect();
    let n = v[len - 1] + 1;
    (v, n)
}

/// How far the tile is from flat cells of these periods and phases: the mean of |px - its cell's mean|.
fn residual(t: &Tile, px: f64, py: f64, fx: f64, fy: f64) -> f64 {
    let (xs, nx) = cell_of(TILE, px, fx);
    let (ys, ny) = cell_of(TILE, py, fy);
    let mut sum = vec![0u32; nx * ny];
    let mut count = vec![0u32; nx * ny];
    for (r, row) in t.0.chunks_exact(TILE).enumerate() {
        let at = ys[r] * nx;
        for (c, v) in row.iter().enumerate() {
            sum[at + xs[c]] += u32::from(*v);
            count[at + xs[c]] += 1;
        }
    }
    let mean: Vec<f64> = sum.iter().zip(&count).map(|(s, n)| f64::from(*s) / f64::from((*n).max(1))).collect();
    let mut total = 0.0;
    for (r, row) in t.0.chunks_exact(TILE).enumerate() {
        let at = ys[r] * nx;
        for (c, v) in row.iter().enumerate() {
            total += (f64::from(*v) - mean[at + xs[c]]).abs();
        }
    }
    total / (TILE * TILE) as f64
}

/// A tile's cells at their best phase over the same cells half a period off (1: no better than chance).
fn tile_fit(t: &Tile, px: f64, py: f64) -> f64 {
    const PHASES: usize = 6;
    let best = |period: f64, along_x: bool| {
        (0..PHASES)
            .map(|i| i as f64 * period / PHASES as f64)
            .map(|f| (if along_x { residual(t, period, 1e9, f, 0.0) } else { residual(t, 1e9, period, 0.0, f) }, f))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0.0, |x| x.1)
    };
    let (fx, fy) = (best(px, true), best(py, false));
    residual(t, px, py, fx, fy) / residual(t, px, py, fx + px / 2.0, fy + py / 2.0).max(1e-6)
}

fn percentile(sorted: &[f64], at: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * at).round() as usize]
}

/// (median, 80th percentile) of the tiles' fit at this grid; it stops early where the first tiles already say no.
fn grid_fit(ts: &[Tile], px: f64, py: f64) -> (f64, f64) {
    let step = (ts.len() / MIN_TILES).max(1);
    let few: Vec<f64> = ts.iter().step_by(step).map(|t| tile_fit(t, px, py)).collect();
    let mut sorted = few.clone();
    sorted.sort_by(f64::total_cmp);
    if percentile(&sorted, 0.5) >= PASS_MEDIAN + 0.1 {
        return (percentile(&sorted, 0.5), percentile(&sorted, 0.8));
    }
    let mut all: Vec<f64> = ts.iter().map(|t| tile_fit(t, px, py)).collect();
    all.sort_by(f64::total_cmp);
    (percentile(&all, 0.5), percentile(&all, 0.8))
}

/// The real size of a page of gray pixels by rows. None: no grid of blocks, or not sure of one: it says nothing then.
pub fn detect(g: &[u8], w: usize, h: usize) -> Option<RealSize> {
    if w < TILE * 2 || h < TILE * 2 || g.len() != w * h {
        return None;
    }
    let (across, down) = (peaks(&differences(g, w, h, true)), peaks(&differences(g, w, h, false)));
    // (the same period on both axes, a pixel is square; the longest that holds is the block: its harmonics hold too,
    // being finer cells, not the other way round)
    let mut pairs: Vec<(f64, f64)> = vec![];
    for (px, rx) in across.iter().filter(|p| p.1 >= PEAK_MIN) {
        for (py, ry) in down.iter().filter(|p| p.1 >= PEAK_MIN) {
            if (px - py).abs() <= SQUARE * px.max(*py) && *rx >= PEAK_MIN && *ry >= PEAK_MIN {
                for m in 1..=3 {
                    let (x, y) = (px * f64::from(m), py * f64::from(m));
                    if (PERIOD_MIN..=PERIOD_MAX).contains(&x) && (x - 8.0).abs() > JPEG_GRID {
                        pairs.push((x, y));
                    }
                }
            }
        }
    }
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.dedup_by(|a, b| (a.0 - b.0).abs() < 0.02);
    let ts = tiles(g, w, h);
    if ts.len() < MIN_TILES {
        return None;
    }
    for (px, py) in pairs {
        let (median, p80) = grid_fit(&ts, px, py);
        if median < PASS_MEDIAN && p80 < PASS_P80 {
            let size = reduced_size(w as u32, h as u32, (px + py) / 2.0);
            if size[0].min(size[1]) < MIN_REAL_SIDE {
                return None;
            }
            return Some(RealSize { period: [px, py], size, factor: f64::from(w as u32) / f64::from(size[0]), confidence: (1.0 - p80).clamp(0.0, 1.0) });
        }
    }
    None
}

/// `w` x `h` reduced `factor` times, the shape kept as close as whole px let it: the height follows from the width, so
/// everything over the page stays where it was to within a px.
pub fn reduced_size(w: u32, h: u32, factor: f64) -> [u32; 2] {
    let rw = (f64::from(w) / factor).round().max(1.0);
    [rw as u32, (rw * f64::from(h) / f64::from(w)).round().max(1.0) as u32]
}

/// What an upscale's options come to on a page, every number whole.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sized {
    /// The size the input is reduced to before the model. None: it goes as it is.
    pub reduce_to: Option<[u32; 2]>,
    /// The size the model's result is resampled to. None: it stays as it came.
    pub fit_to: Option<[u32; 2]>,
    /// The page's size at the end.
    pub out: [u32; 2],
}

impl Sized {
    /// `input`: the picture it upscales (the raw, or the clean view); `raw`: the raw's size; `real`: what it really measures.
    pub fn of(input: [u32; 2], raw: [u32; 2], real: Option<[u32; 2]>, scale: u64, o: &crate::gpu::UpOpts) -> Sized {
        let reduce_to = match o.reduce.as_str() {
            "" => None,
            "real" => real.filter(|r| r[0] < input[0]),
            f => f.parse::<f64>().ok().filter(|f| *f > 1.0).map(|f| reduced_size(input[0], input[1], f)),
        };
        let [mw, mh] = reduce_to.unwrap_or(input).map(|v| v * scale as u32);
        let whole = |v: f64| v.round().max(1.0) as u32;
        let number = |s: &str| s.parse::<f64>().unwrap_or(1.0);
        let fit_to = match o.fit.split_once(':') {
            Some(("h", v)) => Some([whole(f64::from(mw) * number(v) / f64::from(mh)), whole(number(v))]),
            Some(("w", v)) => Some([whole(number(v)), whole(f64::from(mh) * number(v) / f64::from(mw))]),
            Some(("raw", v)) => Some([whole(f64::from(raw[0]) * number(v)), whole(f64::from(raw[1]) * number(v))]),
            _ => None,
        }
        .filter(|f| *f != [mw, mh]);
        Sized { reduce_to, fit_to, out: fit_to.unwrap_or([mw, mh]) }
    }

    /// [`Sized::of`] on a page: its picture's size and its raw's real one (read when the options ask for it).
    pub async fn of_page(page: &Page, clean: bool, scale: u64, o: &crate::gpu::UpOpts) -> Sized {
        let raw = page.raw_size().map_or([1, 1], |(w, h)| [w, h]);
        let input = if clean { page.psd_size().map_or(raw, |(w, h)| [w, h]) } else { raw };
        let real = if o.reduce == "real" { cached_or_detect(page).await.ok().flatten().map(|r| r.size) } else { None };
        Sized::of(input, raw, real, scale, o)
    }

    /// What the person should know before it is queued, when the page ends up smaller than its raw (`reduce=real`, then
    /// 2x: 1804 px over a raw of 2895) or not a whole number of times it: every size read on it changes by that.
    pub fn warning(&self, raw: [u32; 2]) -> Option<String> {
        let k = f64::from(self.out[0]) / f64::from(raw[0].max(1));
        let whole = (k - k.round()).abs() * f64::from(raw[0]) < 1.0;
        if k < 1.0 {
            Some(format!("the page will be {} px wide, smaller than its raw ({} px, x{k:.2}): its letters and every size on it shrink with it, and the raw's details are lost; without &reduce= (or with a smaller one) it stays at least the raw's size", self.out[0], raw[0]))
        } else if !whole {
            Some(format!("the page will be x{k:.2} its raw ({} px over {} px), not a whole number of times: raw px still work, sizes in page px are x{k:.2}", self.out[0], raw[0]))
        } else {
            None
        }
    }

    /// The times the page's picture grows: the page at the end over the page now (`clean`), or over the raw.
    pub fn times(&self, page: &Page, clean: bool) -> f64 {
        let from = if clean { page.psd_size() } else { page.raw_size() };
        from.map_or(1.0, |(w, _)| f64::from(self.out[0]) / f64::from(w.max(1)))
    }
}

/// [`detect`] on an image's file.
pub fn detect_file(path: &Path) -> anyhow::Result<Option<RealSize>> {
    let img = image::ImageReader::open(path)?.with_guessed_format()?.decode()?.into_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok(detect(img.as_raw(), w, h))
}

/// What's kept beside a page, for the raw it was read from.
#[derive(Serialize, Deserialize)]
struct Cached {
    len: u64,
    modified: u128,
    found: Option<RealSize>,
}

fn cache_path(page: &Page) -> PathBuf {
    page.dir.join(".capikoma").join("realsize").join(&page.chapter).join(format!("{}.json", page.page))
}

fn stamp(raw: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(raw).ok()?;
    Some((m.len(), m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos()))
}

/// What's known of this page's raw without reading it. None: not read yet (`Some(None)`: read, nothing found).
pub fn cached(page: &Page) -> Option<Option<RealSize>> {
    let raw = page.raw()?;
    let (len, modified) = stamp(&raw)?;
    let c: Cached = serde_json::from_slice(&std::fs::read(cache_path(page)).ok()?).ok()?;
    (c.len == len && c.modified == modified).then_some(c.found)
}

/// One page's real size, read at most once for each raw; a blocking thread, one at a time (at most a core of the server,
/// however many pages are asked at once).
pub async fn cached_or_detect(page: &Page) -> anyhow::Result<Option<RealSize>> {
    static ONE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    if let Some(found) = cached(page) {
        return Ok(found);
    }
    let _turn = ONE.acquire().await?;
    if let Some(found) = cached(page) {
        return Ok(found);
    }
    let raw = page.raw().ok_or_else(|| anyhow::anyhow!("no raw"))?;
    let path = cache_path(page);
    tokio::task::spawn_blocking(move || -> anyhow::Result<Option<RealSize>> {
        let (len, modified) = stamp(&raw).ok_or_else(|| anyhow::anyhow!("no raw"))?;
        let found = detect_file(&raw)?;
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        crate::store::write_atomic(&path, &serde_json::to_vec(&Cached { len, modified, found: found.clone() })?)?;
        Ok(found)
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_smaller_than_its_raw_is_warned() {
        let o = crate::gpu::UpOpts { reduce: "real".into(), ..Default::default() };
        // the letterer's page: a raw of 2895 px that is really 902 px, 2x
        let s = Sized::of([2895, 4000], [2895, 4000], Some([902, 1246]), 2, &o);
        assert_eq!(s.out[0], 1804);
        let w = s.warning([2895, 4000]).unwrap();
        assert!(w.contains("smaller than its raw") && w.contains("x0.62"), "{w}");
        // 4x of the same: bigger, not whole
        let s = Sized::of([2895, 4000], [2895, 4000], Some([902, 1246]), 4, &o);
        assert!(s.warning([2895, 4000]).unwrap().contains("not a whole number"));
        // a plain 2x: nothing to say
        let s = Sized::of([1000, 1500], [1000, 1500], None, 2, &crate::gpu::UpOpts::default());
        assert_eq!(s.warning([1000, 1500]), None);
    }

    /// A made-up page with the things that fool a look at the spectrum alone: smooth shading, hard lines at any place.
    fn drawing(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut g = vec![0u8; w * h];
        let mut rng = seed;
        let mut next = move || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as usize
        };
        for y in 0..h {
            for x in 0..w {
                g[y * w + x] = (120.0 + 60.0 * ((x as f64 / 37.0).sin() + (y as f64 / 53.0).cos())) as u8;
            }
        }
        for _ in 0..(w * h / 120) {
            let (x0, y0, len, value, flat) = (next() % w, next() % h, 3 + next() % 40, if next() % 2 == 0 { 15u8 } else { 240u8 }, next() % 2 == 0);
            let t = 1 + next() % 3;
            for i in 0..len {
                for j in 0..t {
                    let (x, y) = if flat { (x0 + i, y0 + j) } else { (x0 + j, y0 + i) };
                    if x < w && y < h {
                        g[y * w + x] = value;
                    }
                }
            }
        }
        g
    }

    /// Enlarged with blocks (no smoothing, what a PDF's viewer does at this factor).
    fn nearest(g: &[u8], w: usize, h: usize, f: f64) -> (Vec<u8>, usize, usize) {
        let (nw, nh) = ((w as f64 * f).round() as usize, (h as f64 * f).round() as usize);
        let mut out = vec![0u8; nw * nh];
        for y in 0..nh {
            let sy = ((y as f64 / f) as usize).min(h - 1);
            for x in 0..nw {
                out[y * nw + x] = g[sy * w + ((x as f64 / f) as usize).min(w - 1)];
            }
        }
        (out, nw, nh)
    }

    fn jpeg(g: &[u8], w: usize, h: usize, quality: u8) -> Vec<u8> {
        let mut bytes = vec![];
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality).encode(g, w as u32, h as u32, image::ExtendedColorType::L8).unwrap();
        image::load_from_memory(&bytes).unwrap().into_luma8().into_raw()
    }

    /// A 45 degree screentone of `pitch` px over a band of the page, as printed: dots at a lattice on the diagonal.
    fn toned(w: usize, h: usize, pitch: f64, seed: u32) -> Vec<u8> {
        let mut g = drawing(w, h, seed);
        for y in h / 5..h * 4 / 5 {
            for x in 0..w {
                let (u, v) = ((x + y) as f64 / pitch, (x as f64 - y as f64) / pitch);
                let on = (u - u.round()).abs() < 0.3 && (v - v.round()).abs() < 0.3;
                g[y * w + x] = if on { 30 } else { 235 };
            }
        }
        g
    }

    #[test]
    fn a_page_enlarged_with_blocks_says_its_real_size() {
        let (w, h) = (900, 1230);
        let page = drawing(w, h, 7);
        for f in [2.0, 2.5, 3.28, 4.0, 6.6] {
            for q in [None, Some(92u8), Some(75)] {
                let (big, nw, nh) = nearest(&page, w, h, f);
                let big = q.map_or_else(|| big.clone(), |q| jpeg(&big, nw, nh, q));
                let got = detect(&big, nw, nh).unwrap_or_else(|| panic!("{f}x at {q:?}: nothing found"));
                let want = reduced_size(nw as u32, nh as u32, f);
                assert!(got.size[0].abs_diff(want[0]) <= 2 && got.size[1].abs_diff(want[1]) <= 3, "{f}x at {q:?}: {got:?}, the real one is about {want:?}");
                assert!((got.factor - f).abs() < 0.02 * f, "{f}x at {q:?}: {got:?}");
            }
        }
    }

    #[test]
    fn what_isnt_blocks_says_nothing() {
        let (w, h) = (1500, 2100);
        let clean = drawing(w, h, 11);
        assert_eq!(detect(&clean, w, h), None, "a clean page");
        for q in [90, 60, 30, 12] {
            assert_eq!(detect(&jpeg(&clean, w, h, q), w, h), None, "JPEG's grid at quality {q}");
        }
        for pitch in [3.0, 3.22, 4.6, 6.6, 9.0] {
            let tone = toned(w, h, pitch, 13);
            assert_eq!(detect(&tone, w, h), None, "a tone of {pitch}");
            assert_eq!(detect(&jpeg(&tone, w, h, 80), w, h), None, "a tone of {pitch} in a JPEG");
        }
        // (a smooth enlargement has no blocks to copy; the model does well with it)
        let small = drawing(600, 840, 17);
        let img = image::GrayImage::from_raw(600, 840, small).unwrap();
        let big = image::imageops::resize(&img, 1968, 2755, image::imageops::FilterType::CatmullRom);
        assert_eq!(detect(big.as_raw(), 1968, 2755), None, "a bicubic enlargement");
        // (too little ink to tell)
        assert_eq!(detect(&vec![255u8; w * h], w, h), None, "a blank page");
        assert_eq!(detect(&[0u8; 100], 10, 10), None, "too small");
    }

    #[test]
    fn the_shape_stays_when_reduced() {
        assert_eq!(reduced_size(2957, 4046, 3.28), [902, 1234]);
        assert_eq!(reduced_size(5966, 4046, 6.613), [902, 612]);
    }

    #[test]
    fn what_the_options_come_to() {
        use crate::gpu::UpOpts;
        let o = |reduce: &str, fit: &str| UpOpts { reduce: reduce.into(), fit: fit.into(), ..Default::default() };
        let (raw, real) = ([2957, 4046], Some([902, 1234]));
        // (nothing asked: the raw x the scale, no resample)
        assert_eq!(Sized::of(raw, raw, real, 2, &o("", "")), Sized { reduce_to: None, fit_to: None, out: [5914, 8092] });
        // (the owner's: to its real size, 4x)
        assert_eq!(Sized::of(raw, raw, real, 4, &o("real", "")), Sized { reduce_to: real, fit_to: None, out: [3608, 4936] });
        // (a whole chapter: a page with nothing found goes as it is)
        assert_eq!(Sized::of(raw, raw, None, 4, &o("real", "")), Sized { reduce_to: None, fit_to: None, out: [11828, 16184] });
        // (by hand, also where nothing was found)
        assert_eq!(Sized::of(raw, raw, None, 4, &o("3.28", "")).reduce_to, Some([902, 1234]));
        // (a whole number of times the raw, the model's pixels resampled)
        assert_eq!(Sized::of(raw, raw, real, 4, &o("real", "raw:2")), Sized { reduce_to: real, fit_to: Some([5914, 8092]), out: [5914, 8092] });
        // (a height or a width: the shape follows from the model's result)
        assert_eq!(Sized::of(raw, raw, real, 4, &o("real", "h:4000")).out, [2924, 4000]);
        assert_eq!(Sized::of(raw, raw, real, 4, &o("real", "w:3000")).out, [3000, 4104]);
        // (exactly the model's isn't a resample)
        assert_eq!(Sized::of(raw, raw, real, 4, &o("real", "h:4936")).fit_to, None);
        // (the clean view of a page already scaled: the real size is the raw's, whatever the page is now)
        assert_eq!(Sized::of([5914, 8092], raw, real, 4, &o("real", "")).reduce_to, real);
        assert_eq!(Sized::of([5914, 8092], raw, None, 2, &o("2", "")).out, [5914, 8092]);
    }

    #[test]
    fn options_that_cant_be_are_said() {
        use crate::gpu::UpOpts;
        for good in [UpOpts::default(), UpOpts { reduce: "real".into(), ..Default::default() }, UpOpts { reduce: "3.28".into(), device: "cpu".into(), tile: 256, fit: "h:4000".into() }, UpOpts { fit: "raw:2".into(), ..Default::default() }] {
            assert_eq!(good.check(), Ok(()), "{good:?}");
        }
        for bad in [UpOpts { reduce: "0.5".into(), ..Default::default() }, UpOpts { reduce: "x".into(), ..Default::default() }, UpOpts { device: "gpu0".into(), ..Default::default() }, UpOpts { tile: 8, ..Default::default() }, UpOpts { fit: "h:".into(), ..Default::default() }, UpOpts { fit: "z:3".into(), ..Default::default() }, UpOpts { fit: "raw:20".into(), ..Default::default() }] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_cache_follows_the_raw() {
        let dir = std::env::temp_dir().join(format!("capikoma-rawsize-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let raw = dir.join("raw").join("c1");
        std::fs::create_dir_all(&raw).unwrap();
        let (big, nw, nh) = nearest(&drawing(500, 700, 3), 500, 700, 3.0);
        image::GrayImage::from_raw(nw as u32, nh as u32, big).unwrap().save(raw.join("p001.png")).unwrap();
        let page = Page { dir: dir.clone(), project: "x".into(), chapter: "c1".into(), page: "p001".into() };
        assert_eq!(cached(&page), None, "not read yet");
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let found = rt.block_on(cached_or_detect(&page)).unwrap();
        assert!(found.as_ref().is_some_and(|f| f.size == [500, 700]), "{found:?}");
        assert_eq!(cached(&page), Some(found.clone()), "kept");
        image::GrayImage::from_pixel(800, 900, image::Luma([255])).save(raw.join("p001.png")).unwrap();
        assert_eq!(cached(&page), None, "another raw isn't the same page");
        assert_eq!(rt.block_on(cached_or_detect(&page)).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every raw under `CAPIKOMA_TEST_RAWS` (read only): one line each, then the counts. No copy of anything is kept.
    #[test]
    #[ignore = "needs CAPIKOMA_TEST_RAWS: a library's folder; --release for its times"]
    fn every_raw_of_a_library() {
        let root = PathBuf::from(std::env::var("CAPIKOMA_TEST_RAWS").unwrap());
        fn walk(d: &Path, out: &mut Vec<PathBuf>) {
            for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| ["png", "jpg", "jpeg", "webp"].contains(&x.to_lowercase().as_str())) {
                    out.push(p);
                }
            }
        }
        let mut files = vec![];
        for w in std::fs::read_dir(&root).unwrap().flatten() {
            walk(&w.path().join("raw"), &mut files);
        }
        files.sort();
        let (mut found, mut none, mut worst) = (0, 0, 0f64);
        for p in &files {
            let t = std::time::Instant::now();
            let got = detect_file(p);
            let ms = t.elapsed().as_millis();
            worst = worst.max(ms as f64);
            let name = p.strip_prefix(&root).unwrap().display().to_string();
            match got {
                Ok(Some(r)) => {
                    found += 1;
                    println!("FOUND {name} {:?} {ms} ms", r);
                }
                Ok(None) => {
                    none += 1;
                    println!("NONE {name} {ms} ms");
                }
                Err(e) => println!("ERROR {name}: {e}"),
            }
        }
        println!("TOTAL {} found {found} none {none} slowest {worst} ms", files.len());
    }
}
