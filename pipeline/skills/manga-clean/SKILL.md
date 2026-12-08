---
name: manga-clean
description: Clean dialogue/English text from manga pages (SBR scanlation) with eye-picked shape masks + bubble fill / manga LaMa, page by page, WebP output into cleans/, then a 4x detail upscale (MangaJaNai) into cleans_upscaled/. Use when the user asks to clean ("haz los cleans", "limpia") pages or chapters in D:/biblioteca\sbr2.
---

# Manga clean (eye-picked masks)

## One page at a time (user rule)
- **Strictly serial**: one page (or spread) at a time, in order. Never parallel agents, never a batch script that cleans or re-runs several pages without looking at each one.
- Each page is finished (shapes → run → visual check → fixes → `check.py` ok → upscale) and saved **before** the next one starts.
- After each page, give the user a short status line in Spanish: page, what was fixed, OK/pending. Keep replies terse.
- For a long job (whole chapter), post a short progress note every few pages so the user is never left without news.

## Rules (from the user)
- **Clean:** speech bubbles, narration, English titles and chapter lines.
- **Onomatopoeia/SFX in the raw's own alphabet (English) are cleaned**, on the art too (Fire Punch's THOK, BOMP, AAAAAH!): the clean has none of the raw's letters, they are lettered again in Spanish like the raw. Another script's SFX drawn in the art (Japanese on an English raw) stay, part of the drawing, unless the work's rules say otherwise.
  - **Exception: lettering inside a balloon is text, even when it is a sound** (c004 p145 "LICK" in two pink balloons, c003 p108-p109 "THUMP" balloons). The user counts it as untranslated: clean it so it can be typeset in every language.
- **Never erase in-art text**, e.g. the year 1890 on the p003 emblem or the HOLY BIBLE text.
- **Skip:** the cover (p000), blank pages, and `credits.jpg`.
- **Output:** WebP q90 only, no PSD.
  - `D:/biblioteca\sbr2\cleans\` holds the clean at the same size and ratio as the raw. Never scale these.
  - `D:/biblioteca\sbr2\cleans_upscaled\` holds the 4x upscale, made from `cleans\` and nothing else.
- **No paid AI, no new downloads.** Cleaning runs locally on CPU. The only exception is the upscaler, MangaJaNai, which is already installed at `D:/biblioteca\_ai\mangajanai` and runs on the GPU.
- Masks must follow the glyphs. Square patches over art are not acceptable.
- **Bubble outlines are sacred** (user tips, 2026-10-14, after eaten outlines on p017/p019):
  1. The mask covers only the letters. Red letters are picked by red colour (`red`), not by boxes.
  2. The mask never touches the bubble outline: black outline pixels plus a 2–3 px strip next to them are always excluded.
  3. Flat bubbles (white or a flat colour) are filled with their plain colour, never regenerated, so the outline stays intact.
  4. Automatic check after every clean: a dark outline pixel in the raw that comes out light in the clean flags the page (`WARNING` in `pg.py`, `OUTLINE EATEN` in `check.py`). A flagged page is not done until it is fixed or confirmed as a false alarm at 8x.

## Layout (root `D:/biblioteca\sbr2`, override with env `MANGA_ROOT`)
- **Other series** (e.g. Fumando, `MANGA_ROOT=D:/biblioteca/fumando`): raws may be lossless `.png` (the scripts fall back to `.png` when no `.jpg` exists) and much bigger (2160x3072). Glyph detection scales with page height. Upscale those **2x** (`upscale.py <ch> --scale 2`, 2x detail model) instead of 4x. 1x grid readings are even less reliable on big pages: pick at z=2 and expect boxes to need +10-20 px.
- `raw/<vol>/<ch>/<page>.jpg`: pages from the full-colour volumes. A single page is 760x1200; a spread `pAAA-pBBB` is 1520x1200.
- `boxes/<vol>/<ch>/<page>.json`: the shapes you pick (keep them so a page can be re-run).
- `cleans/<vol>/<ch>/<page>.webp`: the clean at the raw's size. All cleaning and re-runs work here.
- `cleans_upscaled/<vol>/<ch>/<page>.webp`: the same clean upscaled 4x (760x1200 becomes 3040x4800) by `upscale.py`. Never edit these pages; re-clean and upscale again instead.
- `_work/`: preview PNGs.

**Raws from the colour volume** (`D:/biblioteca\Volume NN - ...\sbr_color_vNN_KKK[_002|_003].jpg`):
- `_002` is page 2K-2 and `_003` is page 2K-1.
- A file with no suffix is a spread covering 2K-2 to 2K-1.
- `sbr_credits_chapter_0N.jpg` becomes `cN/credits.jpg`.
- Vol 1 chapter starts: c001 p000, c002 p057, c003 p089, c004 p121, c005 p153.

## Tools
Run from `D:/biblioteca`:
```
P=/d/mangas/_ai/venv/Scripts/python.exe
K=.claude/skills/manga-clean/scripts
```
- `$P $K/pg.py grid vol1/c001 p024` writes `_work/grid.png`, a full-page overview (grid every 20 px, labels every 100).
- `$P $K/grids.py vol1/c001 p024 "x0,y0,x1,y1,z;..."` writes `_work/grids.png`. These are zoomed tiles side by side, with lines every 10 px and labels every 50.
  - Page px = x0 + tile_px / z.
  - Use z=3 for picking coordinates. **1x readings are off by about 15 px.**
- `$P $K/pg.py run vol1/c001 p024` writes the webp, plus `_work/clean.png` and `_work/check.png` (shape outlines in green).
- `$P $K/crops.py vol1/c001 v1 "clean:x,y,w,h,z;raw:p024:x,y,w,h,z;done:p023:..."` writes `_work/v1.png`, zoomed crops to compare before and after. z is an integer. Any `_work/<name>.png` is also a source (`<name>:x,y,w,h,z`): save the old clean as a PNG there to compare two methods side by side.
- `$P $K/cmp.py vol1/c001 p024 [scale]` writes `_work/cmp.png`: the whole raw | clean side by side. First look at every page in QA.

- `$P $K/check.py vol1/c001 [p024 ...]` flags saved cleans where a dark outline pixel of the raw (dark stroke near a `bubble*`/`flat`/`paper`/`red` shape that also runs outside it; strong-red ink excluded) came out light: `OUTLINE EATEN ... at x0,y0,x1,y1`. No pages = the whole chapter. `pg.py run` prints the same `WARNING outline eaten` itself.
  - Known false alarms (verified at 8x): p018 (HAA letter tips glued to the outline, 6 px) and p055 (black border of the blue "NYO HO" letters lying on the outline).
- `$P $K/upscale.py vol1/c001 p024` reads `cleans/` and writes the 4x upscale (MangaJaNai IllustrationJaNai V3 **detail**, GPU) to `cleans_upscaled/`, WebP q90.
  - About 15 s per page and about 40 s per spread.
  - With no pages given, it upscales every page that is new or re-cleaned. Add `--force` to redo all of them.
  - Use `--model denoise` only if asked; it loses detail.
  - Spreads are sent as two overlapping halves and stitched back (a whole 4x spread does not fit in RAM). The seam is invisible.
  - Each image runs in its own backend process, with one retry on a CUDA error.
  - A page is written only once it is verified to be exactly 4x.
  - **Flat greys:** on a page of flat grey shapes (deathnote p006, a grey logo and splatters on black), the model invents a dot screen and lightens the grey (115 → 180). Compare the median grey of the upscale with the clean's. If it's off, upscale that page with plain Lanczos instead.

Only Read the PNGs you need, and keep image count low.

## Shapes JSON
The format is `{"<label>": [shape, ...], ...}`. Each shape is one of:
- `[x0,y0,x1,y1]` rect
- `[cx,cy,r]` circle
- `[xa,ya,xb,yb,r]` thick line

The label prefix picks the method:

| prefix | use | what changes |
|---|---|---|
| `bubble ...` | text on a flat or gradient bubble (any colour) | Only glyph pixels plus their halo change, filled from the bubble's own colour (push-pull + relaxation). Polarity (dark or light text) is detected automatically. Strokes crossing the shape border are kept, so an oversized box does not erase the outline. |
| `bubbleg ...` | dense text on a **gradient** bubble (e.g. the yellow→white p006 "books" bubble) where `bubble` leaves vertical streaks / a squarish block | Same mask as `bubble`, but the fill comes from a denoised boundary, with grain added to match the bubble's noise. |
| `bubblep ...` | **vertical** gradient bubble/narration where `bubble` leaves letter-shaped light ghosts (p028 yellow OUR LAND, p046 yellow narration, p041 lilac) | Models the bubble as a smooth per-row curve + column offset, replaces text and any pixel off the model (ghosts) inside the shapes, with matched grain. Bad on horizontal/radial gradients (p042 lilac): keep `bubble` there. Also the best finish for **bold text on flat/beige/yellow boxes** where `flat`/`bubble` leave faint letter ghosts or a grainy block (p104 beige bubbles, p105 yellow narration, p106 OOOO). Grain is a robust estimate (median abs dev), so it matches the bubble. |
| `fill ...` | outlined title on a **plain band** (p089 `#3 JOHNNY JOESTAR` white-outlined black letters on the black strip) where `flat` leaves letter-shaped ghosts (letter insides darker than the band) | The whole shape is replaced by a smooth fill from the band pixels around it + grain. Keep the shape on the band only. Text crossing onto art next to it (p089 `#3`): `rim` + `glyph` on the same box. |
| `bubblec ...` | background lit in **vertical bands** (colour changes along x: p083 yellow-white-yellow behind YOU BASTARD) where `bubble`/`bubbleg` leave ghosts and `bubblep` leaves noisy blobs | Per-column median of the background + smoothed per-row offset, robust grain. |
| `bubblex ...` | text that **sticks out of the bubble** onto the art (p010-p011: "DISTANCES!" and "BEFORE." over speed lines) | Finds the bubble interior (bubble-coloured area, letters inside filled). Glyph pixels inside get the `bubble` fill; glyph pixels outside go to LaMa, which redraws the art there instead of leaving white square bumps on the bubble. The boxes must still cover the whole text. |
| `bubbleo ...` | outlined text on a smooth background | Like `bubble`, but removes both dark and light strokes. |
| `red ...` | small red letters in white bubbles, even **glued to the outline** (p018/p019 "HAA") | Letters picked by colour (R−max(G,B) > 18; > 24 if touching the outline), never by darkness, so the black / bluish-black outline is never in the mask, even where the JPEG tints it red from warm art (+18..+23). Inside the white interior any non-white speck is also text. Flat white bubbles get plain white. One box per bubble, covering the whole bubble, is fine. A `WARNING` on letter tips glued to the outline can be a false alarm: confirm with a 8x crop. |
| `flat ...` | outlined text on a flat-colour bubble (e.g. white-on-orange WHY YOU, yellow KOMODO on p030) | Every pixel far from the bubble's dominant colour is text; same fill as `bubble`. Use when `bubbleo` leaves the text untouched (gap between text and outline links them). |
| `paper ...` | text printed on plain paper next to line art (p056 author's note) | Glyph pixels plus any halo become the paper colour. Strokes crossing the shape border (line art) are kept. Use one box per text line so art lines cross the box borders. LaMa (`_again`) on plain paper invents ghost text, so avoid it. |
| `glyph ...` | text over textured art | LaMa on glyph pixels + 3 px. |
| `key X,Y\|auto\|hN\|white G ...` | coloured title lettering (e.g. the red title on p004-p005: `key h0 6`) | LaMa on that colour inside the shapes, grown G px. |
| `rim ...` | text with a white rim over art (p016 narration) | Mask = white rim + the letters it encloses (not the whole box), LaMa at **0.5x** so big blocks continue hair/gradients instead of inventing noise. One generous box per block (line boxes leave rim strips); keep it off white bubbles/eye whites. |
| `rimf ...` | same, small text over fine texture (p016 "CLIMBING" over rock) | Rim mask, LaMa at full res (0.5x blurs texture). |
| `thick ...` | bold lettering with a white rim over art that has white areas (fumando p016 'Sup! / SCREW YOU') where `rim` grabs the white background | Mask = dark strokes thicker than the line art + rim width, LaMa at full res. `thick g10` sets the rim width (default RG/2+4 = 14 on 3072-high pages; g10 keeps hair strands crisp and leaves no ghost letters). `thickh` = LaMa at 0.5x (loses screentone, so avoid it on toned art). Thin leftovers (e.g. an `I`) or white-rimmed drops: small `_again` lines/circles. |
| `paperk [rN] [gN] ...` | small dark lettering with a white rim over white + **screentone** (fumando p023 'Old people?' over tone swirls) where `key white`/`thick` smear or LaMa redraws the letters and `paper` erases the tone | Only whole dark strokes with a core thicker than radius N (`r3` for ~10 px strokes) become paper white (+gN halo, default 3); tone dots stay; cores crossing the shapes (art) are kept, so a box edge cutting through art keeps it; split the box per line to stay off a face outline. Excluded from the outline check. No LaMa. Asides on white paper: `paperk r2 g6`. |
| `rimq ...` | like `rim`, but LaMa at ~600 px page height (env `RIMQ` overrides the scale) | For huge rim blocks on big pages; blurs screentone. |
| `rimo ...` / `rimoh ...` | rimmed text over **halftone** (deathnote p007-p009), where `rim` grabs the white gaps between screen dots and masks the whole box | Screen gaps opened away first, then rim + enclosed letters (bigger close and hole fill). `rimo` = LaMa full res (cleaner on soft or white areas), `rimoh` = 0.5x LaMa (continues big structures such as cloaks, girders and arms better, without the screen). Use one box per line so the rim doesn't merge with white art next to it. On white paper use `glyph` instead (p009 "BUT NOW": `paper` erases notebook lines, `thick` leaves stems). |
| `rimohs ...` | **best default for rimmed text over halftone** (deathnote p008 Ryuk column, p010 sky) | `rimoh` (0.5x LaMa, continues cloaks/girders/clouds), then the raw's screen (1-2 frequencies + phase, fitted on the mid-grey pixels around the mask) is re-applied over the flat grey; solids and white stay. Prints `rescreen: period ..px`. Make line boxes cover the whole rim (a "." or letter rim cut by the box edge leaves a white streak + dark blob). |
| `rimop ...` | rimmed text over structured art (deathnote p009 monitors) | Same mask as `rimo`, progressive LaMa: rings filled outside-in, so frames/beams carry inward. Slow (3-5 min/page); on big dark areas it can leave straight-edged blocks or white blobs, so compare with `rimohs`. |
| `glyphp ...` | big letters over detailed white city/buildings (deathnote p010 "LIFE...WORLD") | `glyph` mask + progressive LaMa: windows/rooflines continue better than with `glyph`. |
| `glyphb [gN] ...` / `glyphbp` | rimmed letters over a **window grid / dense city** (deathnote p010 "LIFE...WORLD") where `glyph` takes every window (contrast test) and LaMa smears the whole facade | Mask = only big dark components (letters; the rim keeps them apart from windows) grown N px (`g14` = letter + its white rim; with less, leftover rim feeds LaMa white). Small bits (hyphen, "...") need their own small `glyph` boxes. LaMa alone leaves a washed-out facade: follow with `_clone`. `glyphbp` = progressive LaMa. |
| `_clone dx dy [gN]` / `_clone 0 P1@Y1 P2@Y2` | rebuild **repeating structure** under the letters, after LaMa (p010) | Every inpainted pixel inside the shapes copies the first non-hole pixel at k*(dx,dy). Masked-only: a wrong period draws letter silhouettes, so measure it on the raw (window rows/columns). `0 33@1300 43@1131` = vertical period varying with y (perspective), rows filled from the source side. `gN` = patch copy for non-periodic texture (skyline): hole grown N px, copied in one piece and feathered (pick a source at the same height, e.g. `-300 0 g12`). Straight edges (parapet lines): short period like `-10 0`. Keep shapes per structure (facade / roof band / sky) so one does not copy into another. |
| `smoothhs ...` | **rimmed text over a plain dot-screen gradient / flat tone** (deathnote p024 "AND HE WATCHED US..." over the dark vignette, "EVERYONE PEPPERED..." over flat screen) where LaMa (`lamhs`) leaves white rim ghosts | Whole shape (one box per line) + any solid-white rim touching it -> smooth tone from the surroundings (normalized gaussian, sigma 80/30/12), then the raw's dot screen re-applied, light greys included. Erases line art under the text: redraw hidden lines with `_ink` thick-line segments (p024 D). `smoothhs n`: no rim growth (unrimmed SFX over a light screen with white areas, p031 HEH!: use a tight polygon). If the log prints a wrong `rescreen: period` (hair/lines in the ring), add `"_sfit": [[x0,y0,x1,y1]]` = a clean raw screen sample. |
| `lamhs ...` | **big rimmed text block filling a toned wall/background** (deathnote p023 "IT WASN'T REALLY A CONVERSATION…") where `rimohs` grabs the rim badly and `glyphb` misses letters | Whole shape (one box per line) -> 0.5x LaMa (continues wall panels/frames), then the raw's dot screen re-applied (as `rimohs`). |
| `lama ...` / other | last resort | LaMa on the whole shape: erases line art inside the box, smears faces. |
| `_again` | leftover ghosts | Inpainted a second time. |
| `_white` | a letter glued to an art outline on white paper (fumando p036 's' touching a face), stray dots | Shapes set to the surrounding paper white, applied last (after LaMa). Keep the shape off the outline pixels. |
| `_ink` | an outline hidden under letters that needs redrawing (fumando c004 p045 burst bottom under "!!!") | Shapes (use thick lines `[xa,ya,xb,yb,r]`) painted solid black, applied after `_white`. Match the outline width (r = half the stroke). |
| `glyphb ... rN aN` | rimmed bold letters over **thin kana/kanji text or hatching** (deathnote p011 D/E over a newspaper) | `rN` = keep only components holding a stroke core of radius N (bold letters yes, thin Japanese strokes no); `aN` = min area (default 400) to catch small letters. e.g. `glyphb r2 a120 g8`. |
| `_tone G [sX0,Y0,X1,Y1]` | **hidden flat halftone** under a dense text block (p011 magazine header) where LaMa makes blocky smears | Shapes filled with grey G, then the raw's dot screen is fitted and re-applied. `s...` = fit the screen on that clean raw sample only (needed when the ring holds letters/other screens; must sit within ~80 px of the shapes). G = mean grey of that sample. |
| `brights T G` / `brightsr T G` | **white letters over a dot screen** (deathnote p012 "NATIONAL POLICE AGENCY" sign over a gradient) | Mask = pixels whose whole 3x3 neighbourhood is > T (150; the screen always puts a dot within reach, so the background never passes but hairlines and serifs do), components > 25 px, grown G (5-7: on dark screens the letters have a fused black halo). `brights` = 0.5x LaMa + rescreen; `brightsr` = each row takes the mean tone around the letters (for a tone ramp along y), then rescreen. Keep straight art lines (dividers) out of the boxes. Follow with `_sclone`. |
| `_sclone [yN]` | rescreen dots come out soft or out of phase on **dark screens** (letter ghosts) | Every filled pixel copies the nearest raw pixel exactly one halftone-lattice step away (steps from the fitted screen, \|ty\| <= N, default 4, so a vertical ramp keeps its level). Sources are raw only, at least 5 px from the fill. Keep the box off panel borders and sign edges: they get copied as dashes. `xN` = \|tx\| <= N (default 240); `e` = nearest step first (best on **speed-line screens**, deathnote p020 ZSH; the default prefers horizontal steps and bands the streaks), `v` = vertical steps first. Split the area into several `_sclone` keys (own polygons) so dark streaks are not copied into a light part. |
| `_copy dx dy` | a **repeated element** hidden by letters that also appears intact elsewhere (p011 forum post header "○○○○ :") | Shapes overwritten with the clean at (x+dx, y+dy), after `_white`. Measure the offset with template matching on the raw. |
| `_bw` | LaMa grey fuzz at the end of a solid black bar | Shapes posterized to black/white (gauss 1, <80 → black), after `_white`, before `_ink`. |
| polygons | any `_white` / `_ink` / `_tone` / `_copy` (and other) shape | A shape with >= 6 values `[x,y,x,y,x,y,...]` is a filled polygon: follows tilted magazine/panel edges (p011). |

**Defaults:**
- Use `bubble` for nearly everything.
- **Very bold letters** (strokes thicker than ~2xRG, e.g. fumando p021 EVENIN', p023 I SEE) survive `bubble` (only thin parts go): use `flat` + a second `bubble` label with the same box right after it (flattens flat's faint letter ghosts to plain white).
- **Bubble outlines are never touched**: `bubble*` drops dark (V<110) strokes crossing the shapes plus a 2 px strip from the mask. A letter glued to the outline may stay: fix it by hand (`red`, tighter shapes), never by eating the outline.
- **Flat bubbles get a plain fill** (automatic in `bubble`): a flat white bubble → plain white; a flat coloured bubble (peach p040, orange, blue) → its median colour plus matching grain. Faint ghosts (letter halo the glyph mask missed) inside the shapes are flattened too, outline strip excluded.
- Red text in a white bubble: try `red` with one box over the whole bubble. If it leaves leftovers, go back to `bubble` with a box a few px wider than the text. Dark maroon letters (p082 NOOO) are not picked by `red` at all: use `bubble` directly.
- **Text over art** (white-rimmed narration): no method wins everywhere. Try `rim`, `key white 4` and `lama`, save the previous clean as a PNG in `_work/`, compare with `crops.py`, keep the best per block (they can be mixed on one page). Seen so far: p012-p013 `key white 4` (keeps texture), p018 bottom `lama`, p054 `rim` for STAND / `lama` for WHY over the boot. p087 narration over screened sky and a tree: `rimf` (keeps the dot screen and branches; `rim` blurred the sky and smeared the tree).
- For a bubble, the box must cover all the text and stay inside the bubble. Small overshoots are safe.
- Use one box per bubble, or several small ones for odd shapes.
- Use thin line shapes for vertical "HAA" letters in narrow bubbles.

## Capikoma (review app, replaces the old visor)
The user reviews and corrects pages in **Capikoma**, at http://127.0.0.1:7879/capikoma/. The code is in `D:/biblioteca\capikoma` (private repo github.com/ChoqueCastroLD/capikoma).
- `D:/biblioteca/visor.html` is retired.
- In Capikoma the user can redraw the mask (`boxes/<ch>/<pg>.json`: rectangles, circles, strokes, polygons, and a `lama` brush). *Guardar y regenerar* re-runs the clean, the upscale and the texts.
- Its state lives in `<project>/.capikoma/`. The helper is `$P .claude/skills/manga-type/scripts/capikoma.py`; `<project>` is the folder under `D:/biblioteca`, e.g. `sbr2`.
- **Notes are your to-do list.**
  - Before a job and before you call a chapter done, run `capikoma.py notes <project> <ch>`. It lists the open notes with their region in raw px and their layer.
  - The `clean`, `up` and `raw` layers, and "mal cleaneado" on a language layer, are yours.
  - When a note is fixed and checked, run `capikoma.py done <project> <id> "<qué se arregló>"`. Never delete notes.
- **History.** Before you overwrite an existing mask, run `capikoma.py snap <project> <ch> <pg> mask`, so the user can undo it from Capikoma.
- **Approval.** `capikoma.py review <project> <ch>` shows the approvals.
  - Only the user approves; never write `approved` yourself.
  - A re-clean changes the typesets of every language. Tell the user which pages need regenerating and another look.

## Per-page loop (two visual passes)
0. Run `capikoma.py notes <project> <ch>` for open notes on the page.
1. Run `pg.py grid` for the overview. List every dialogue or text block, ignoring SFX.
2. Run `grids.py` with z=3 over each text block (several per call), then write the JSON.
3. Run `pg.py run`, then use `crops.py` on each bubble (clean vs raw) to check.
4. Fix any leftovers by extending the box or adding small shapes. If the bubble outline was eaten, the box crossed it, so shrink it. Re-run.
5. Validate the final clean with `crops.py` (clean vs raw). Check for no half-cut letters or letter fragments, no ghost text, no broken or eaten bubble outlines (`pg.py run` must print no `WARNING outline eaten`; `check.py` must say `ok`), no square patches, and no SFX or in-art text touched.
6. **Only once the page passes**, upscale it as the last step: `$P $K/upscale.py <vol/ch> <page>` (4x detail, written to `cleans_upscaled/`). If the page is re-cleaned later, upscale it again (or run `upscale.py <vol/ch>` with no pages to catch every stale page).
7. Close any note the page answered with `capikoma.py done`. Give the status line, then move to the next page. Spreads stay as one file.

## Chapter QA (when asked to "revisa / haz QA" of a chapter)
Same rule: one page at a time, in order (p003 onward, spreads included; skip p000, blank pages, credits).
1. `check.py <vol/ch>` once for the list of flagged pages; fix those first if the user reported them.
2. For each page: `pg.py run` (picks up the latest pg.py fixes) → `check.py` → `cmp.py` (whole page raw | clean) → `crops.py` at 2–3x on every coloured / gradient bubble and every text-over-art block. Look for: leftover letters or punctuation outside the box, letter-shaped ghosts (check gradients with high contrast), smears on art, eaten outlines, SFX or in-art text touched.
3. Fix, re-run, verify, upscale, status line. Pages with no text to clean (only SFX / in-art text) still get a clean (= raw) and an upscale.
4. If `pg.py` itself is improved mid-chapter, re-run the pages already reviewed, diff the old and new cleans, look at the changed regions, and re-upscale (`upscale.py <vol/ch>` with no pages).
5. At the end, confirm all cleans have a fresh 4x upscale and tell the user which typesets (`type_es`) need regenerating, because their cleans changed.

**Typical leftovers:**
- White square bumps sticking out of the bubble shape, where the text overflowed onto the art. Use `bubblex`.
- A squarish block, a seam or vertical streaks in a gradient bubble (check with high contrast). The user notices them through the text (c004 p148-p149: a vertical seam left by `bubble` read as "un cuadrado detrás del texto"). Use `bubbleg`, with one box per text line so the boxes stay off the outline.
- Letter-shaped light ghosts in a vertical gradient bubble: use `bubblep`; horizontal bands (yellow-white-yellow): `bubblec`. (Flat white and flat coloured bubbles now get a plain fill and their faint ghosts flattened automatically in `bubble`.)
- Letters at the box edge are left whole, because strokes crossing the border are protected. Widen the box. Common case: the last line or the `!`/`?` of the bubble (p020 WAAAAA!, p026 TRAINING?, p047 ONE MORE): boxes are often 2–10 px short.
- Punctuation (`'`, `...`, `!`) sits outside the box, e.g. the tip of an apostrophe (p046).
- Faint text halos.
