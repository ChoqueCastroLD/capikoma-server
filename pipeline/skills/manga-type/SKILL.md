---
name: manga-type
description: Typeset translated Spanish text onto the cleaned 4x pages of the SBR scanlation (D:/biblioteca\sbr2) as editable PSD type layers via Capishot, plus a PNG, into type_es/. One page at a time, matching the raw's lettering (font, weight, colour, rotation, layout) and never covering bubble or panel borders. Use when the user asks to typeset ("typea", "haz el type", "type del cap N") or to fix typeset pages.
---

# Manga typeset (Capishot PSD + PNG)

Work one image at a time: one chapter, then one page, never in parallel and never with parallel agents. Save each page to its folder as soon as it is done, and show the result (raw | ours) before moving on. Keep replies short and in Spanish.

## Rules (from the user)

- **Output:** `type_es/<vol>/<ch>/<page>.psd` and `.png`.
  - The PSD must have **real editable type layers**, written by Capishot (`D:/biblioteca\capishot`). Raster text is not acceptable.
  - Each page also has a `.json`, which is the source the PSD is built from.
- **Base image:**
  - Always typeset on `cleans_upscaled/` (4x).
  - Never on `cleans/` or the raw, except a page with nothing to clean (see "Which pages" below).
  - JSON coordinates and sizes are in **raw px**. The script multiplies them by 4.
- **Fonts:** only from `D:/biblioteca\fuentes`.
- **No paid AI and no downloads.** Everything runs locally.
- **Never clean:**
  - That is the clean subagent's job (skill `manga-clean`), and you must not edit that skill.
  - If you see a clean defect, **report it only**. Examples: smudges, square cut-outs in a bubble outline, ghost letters.
  - If cleans or upscales get updated, regenerate the pages (see `retype.py`).
- **SFX drawn in the art in another script (Japanese onomatopoeia on an English raw) are not translated.** They are part of the drawing. English ones on the art are translated to a Spanish sound of the raw's length (THOK → ¡TOC!, BOMP → ¡POM!) and lettered like the raw, never left in English.
  - **But lettering inside a balloon counts as text, even if it is a sound** (c004 p145 "LICK" in pink balloons, c003 p108-p109 "THUMP"). The raw is the English edition, so any English left in a balloon is untranslated in every language: it gets cleaned and typeset in ES, EN and PT (EN redone in our lettering too).
  - Before calling a page done, scan the raw for source-language lettering that has no item yet.
- **Which pages go into `type_es`:**
  - Every page of the chapter, **including pages with no text**: spreads or art-only pages such as p007 or p049 get a JSON with empty `items` and a render.
  - **These stay out:**
    - the volume cover (p000), which is not part of the chapter;
    - blank pages (p002);
    - `credits.jpg`, because the team makes its own credits.
- **Glossary:** `sbr2/glosario.txt` is the source of truth for fixed terms and style. Keep it up to date. The main points:
  - Latin American neutral Spanish, with "ustedes" (never "vosotros"). Use "usted" in formal speech (e.g. "Sr. Steel").
  - Number format as in the raw: `$1,200`.
  - Ordinals: `2DO`, `3ER`.
  - Emphasis: `*‘WORD’*`.
  - Laughter: `JA JA`. Panting: `HAA`.
- **Translate the meaning, not word for word, and keep the tone:**
  - The user corrected these earlier: "WHY YOU" means "¿POR QUÉ TÚ…?", not "MALDITO".
  - p054: a sentence split across two bubbles is translated as one sentence, split in reading order (right to left), e.g. "¡¿POR QUÉ MIS... MIS PIERNAS... NO PUEDEN..." → "PARARSE...?! NADIE ME ESTÁ SUJETANDO NI NADA...".
  - Use correct Spanish punctuation, with opening `¡ ¿` and `¡¿ … ?!`.
- **Natural Spanish, never a calque** (user, Your Eyes Only c001, 2026-10-28: "traducciones raras", "se leen raro"):
  - Don't keep the source's word order, idioms or filler ("as well", "in the first place", "it seems that").
  - No redundancy: "AUN AHORA, ELLA TODAVÍA NOTA MI PRESENCIA" → "INCLUSO AHORA PUEDE NOTAR QUE ESTOY AQUÍ";
    "VODKA Y SCARLET TAMBIÉN HOY ESTÁN DISCUTIENDO" → "VODKA Y SCARLET ESTÁN DISCUTIENDO OTRA VEZ".
  - The shortest natural phrasing: "HARÉ LO QUE SEA NECESARIO PARA QUE" → "HARÉ LO QUE SEA PARA QUE";
    "¿YA ESTABAS ENTERADA DE TANTO?" → "¿YA SABÍAS TODO ESO?".
  - The same rules are in page.py `TRANSLATION_QUALITY`, which goes into every AI reading and translation.
- **Size, weight and outline** (same review): the Spanish was smaller and thinner than the English scan's lettering,
  and hard to read on translucent balloons and over the drawing.
  - Size = the scan's letter height (100 %), not less; shrink only to fit.
  - A soft faux bold on every text, and a thin white outline (4 px raw) that cuts the drawing's lines under the letters.
  - Per work in rules.yaml: `obra.negrita: true`, `obra.contorno: 4` (both on for new works).
- **A title the raw draws behind translucent balloons** (Your Eyes Only c001 p005, "ASTON MACHAN HERE"): copy the
  composition, not just the words.
  - Same place, same letter height: lay it out at the size that fits (`add_text` with `lock`), then grow it with
    `{"op":"text","size":…,"hscale":70-85}` (taller, narrower letters) and recentre with `dx`/`dy` on the raw's lettering.
  - All in black: the grey the raw shows inside a balloon is the balloon's veil. Fit an ellipse to each balloon's
    outline (cv2.fitEllipse on its dark pixels) and `{"op":"fade","shapes":[ellipse polygon],"density":65}` on the title.
  - The balloon's own dialogue goes on top: re-add it after the title (a newer layer is drawn over).
  - A title the raw cuts with the panel or page edge: write it whole and let it run off (the page clips it), and hide
    what crosses a panel border with `fade` density 100 on the area outside the panel.
  - Where the clean broke the balloon's outline (Manga LaMa leaves a thick smudge), `outline` redraws it: fit the curve
    on the outline's top edge around the damage (cv2.fitEllipse on the first dark pixel of each column), sample its
    points, and use an `erase` band wide enough to swallow the whole smudge (±60 px there): the band is filled from
    clean paper on both sides, so a narrow band drags the smudge's grey back in.
- **When the user says "it's perfect, only fix X":**
  1. Back up the JSON to `_work/<pg>.bakN.json`.
  2. Change only X.
  3. Diff against the backup to confirm that only those items changed.
  4. Don't touch anything else on that page.

## Layout criteria (all learned from the user's corrections)

1. **Never cover the bubble border or panel lines.**
   - Neither the letters nor their outline may cover a bubble's outline or a panel border, unless the raw does it too.
   - This also applies to free text over art (e.g. p016 "¿ESTÁS LOCO? SANDMAN" covered panel lines; c004 p124 "Puedo usar mi cuchillo" crossed the panel line).
   - `edgecheck.py` skips free text, and its `out=` is **not** automatically a false positive: look at every flagged item at full resolution (c004 p138-p139 was flagged and real).
2. **No text may be cut off by the page edge**, unless it is cut in the raw too (p053 "CURIOSIDAD..." was cut on the left). Run `edgecut.py` after every batch.
3. **Optical centring, not mathematical centring.**
   - The user said: "no tienen que estar matemáticamente centrados, tienen que verse centrados".
   - Put the ink-block centre on the bubble interior's centroid (`bubgeo.py`). Run the column along the bubble's axis.
   - On spiky, irregular or tilted bubbles that narrow, move the column toward the wide side until no letter is near the edge.
     - p024 "¿ALGUIEN LOS TALLÓ?": move it toward the empty space.
     - p014 "¡AAAA": lower it so the corner A clears the edge.
4. **Geometric block:**
   - Lines follow the bubble shape: oval or diamond in round bubbles (short-long-short), rectangle in narration boxes (`shape: box`).
   - Avoid a short word (article or preposition) alone on a line or at the end of a line.
   - Hyphenate (`SUFI-\nCIENTES`) only when there is no other way.
5. **Size = the raw's cap height.**
   - Measure the raw's letter height and match it.
   - Too large looks too heavy. Too small looks lost: the user asked several times to "agrandar" texts that were smaller than the raw.
   - If the Spanish is longer, first rebreak into more lines like the raw, and only then shrink.
6. **Line breaks:**
   - Try to mirror the raw's rhythm and number of lines.
   - When the user prefers one break over another, follow it: p030 "¡PARA ESO LE PAGO!" stays on one line.
7. **Emotion as in the raw:** font, weight, italic, colour and rotation.
   - Shouts: bold or bold italic. Normal dialogue: regular. Rotated or tilted text: `rotate`.
   - In this repo, `rotate` − means the text rises to the right.
   - Measure the angle against the raw with `redfit.py` / `rawink.py` and aim for about 1 px / 1°.
   - p055 "NYO HO": rotate −15 plus a dark drop shadow, like the raw.
8. **Weight:**
   - The user said "estás abusando del font weight": no faux bold on normal dialogue or calm free text.
   - Use bold only where the raw is visibly heavier: shouts, emphasised words, coloured captions.
9. **Colour:**
   - Use the raw's lettering colour: purple, red, blue or brown on yellow, and so on.
   - Highlighted words take `markcolor`.
   - Over art, black text with a white outline is `color [0,0,0]` + white `stroke`. **Don't invert it** (on p054 it was inverted).
10. **White outline:** text in white bubbles always gets a white stroke, about 0.13 × size (minimum 1). It hides clean leftovers. Run `whitestroke.py`.

## Fonts (`D:/biblioteca/fuentes/...`)

| Use | Font |
|---|---|
| Normal dialogue (page default) | `1. Diálogos Principales/NewWildWordsRoman.TTF` |
| Pages whose English lettering is Astro City (p011–p013 style) | `Fuentes Para Manga & Comic/CC Astro City Int.ttf`, regular |
| Red or coloured shouts | `Fuentes Para Manga & Comic/CC Astro City Int Bold Italic.ttf` + `bold: true` |
| Leaning hand-lettered breaths and short cries (HAA) in red/brown | `Fuentes Para Manga & Comic/CC Wild Words Int Italic.ttf` (use NewWildWordsRoman + bold + rotate when the raw HAA is upright) |
| Bold italic cries and shouts | `Fuentes Para Manga & Comic/CC Wild Words Int Bold Italic.ttf`, `Wild Words Bold Italic.ttf` |
| Spiky bubbles and big shouts | `1. Diálogos Principales/b. Puntas/TOONISH.ttf`, `Komika_Title.ttf` |
| Condensed narration and captions | `Fuentes Para Manga & Comic/CCMegaCityDowntown-Bold.ttf` / `-BoldItal.ttf` |
| Shaky voice or fear (p036) | `Fuentes Para Manga & Comic/CCDanPanosian-Bold.otf` / `-Heavy.otf` |
| Titles | `CCElephantmen-Regular.otf` + `tracking`; `Fuentes CON TILDE/compctak.TTF` (p003, with `shadow`/`bevel`); `Astounder Squared BB Bold.otf` |
| Narration captions with time/place (c004 p121, p137) | first line `Fuentes CON TILDE/Gotham Narrow Bold.otf` (no faux bold), small line `FjallaOne-Regular.otf`; keep every caption of a chapter in the same pair |
| Small hand-written gag notes (c004 p122-p123 "Tallo", p124 "Puedo usar mi cuchillo") | `Fuentes CON TILDE/Avenir Next Rounded W01 Bold.ttf` (the same as the item labels on that page) |
| Sound words inside small coloured balloons (c004 p145 LAME/LICK/LAMBE) | `Fuentes CON TILDE/KGMissKindyMarker.ttf`, colour sampled from the raw letters |
| Big rounded heavy shout (c002 p070 and p083 "YOU BASTARD!") | `Fuentes Para Manga & Comic/Comic Strip W00 Poster.ttf` (BD Cartoon Shout looks closer but has no ¡ or accents) |
| Tall condensed cries (AH!, YAAA!, MOVE!) | `CCMegaCityDowntown-BoldItal.ttf`; add `tracking` −40…−60 when the raw is narrower |
| Marker-pen caption | `Fuentes CON TILDE/KGMissKindyMarker.ttf` (Webcomic whore has no accents) |
| Lone big "?" | `Fuentes CON TILDE/Bernard MT Condensed.ttf` |
| Upright red slab-like shout (c002 p086) | `CC Astro City Int.ttf` + `bold` |

Hollow text (coloured fill with a black outline, e.g. c002 p061 and p085):
- `color` = the fill, `stroke` = `{"size": 2–2.5, "color": "#000000"}`, `bold: true`;
- explicit `leading` (~1.25–1.45), `area: "box"` + `lock` + `cx`/`cy`.

Things to watch:
- **Never use fonts that look like a system default** (the user: "nunca usemos esta fuente por defecto de windows, se ve fea" about Gotham Narrow Book). Pick from `fuentes` the closest to the raw's lettering, and compare on a specimen against a raw crop before committing.
- Check that the font has every glyph you need: accents, ¿ ¡, hyphen. KOMIKAHB has no hyphen.
  - Quick check: in PIL, `ImageFont.truetype(f, 40).getmask(ch).getbbox()` is `None` for a missing glyph (fontTools is not installed).
- Remove the white stroke on pale-yellow or gradient bubbles: it shows as a halo.
- Narration with `*‘EMPHASIS’*` (c002 p087): keep the body text regular, otherwise the emphasis doesn't stand out. Close and reopen `*` on each line when the emphasis spans a break (`*‘GYRO*\n*ZEPPELI’*`).
- If a shout doesn't fit even after rebreaking, change the wording before shrinking below the raw's size (c002: "MOVE!" → "¡A UN LADO!").
- Keep "#1" on the same line as "LA STEEL BALL RUN".
- To find the closest font to a raw, run `fontmatch.py`.

## Page JSON (`type_es/<vol>/<ch>/<page>.json`)

```json
{"font": "D:/biblioteca/fuentes/1. Diálogos Principales/NewWildWordsRoman.TTF", "size": 17,
 "items": [{"box": [x0,y0,x1,y1], "text": "¿QUÉ\nES TODO ESE\nALBOROTO?"}],
 "free_items": [{"box": [...], "text": "...", "free": true, "color": [0,0,0], "stroke": {"size": 3, "color": "#ffffff"}}]}
```

`box` is the area of the original lettering in raw px (from `autobox.py`). Without other keys, the script measures from the raw:
- size from the cap height, leading from the line pitch, colour from the stroke core, width from the block;
- it centres the text halfway between the original lettering and the bubble's middle;
- it tries sizes from 100% down to 75% and picks the best block.

Per-item keys:

**Text and breaks**
- `text`: `\n` forces a break, and hand-made breaks are kept when they fit. `*word*` marks per-character faux bold. `\*` is a literal asterisk: in the JSON it is written `"\\*BOSTEZO\\*"` (p063, where the raw letters `*YAWN*`).

**Font and size**
- `font` overrides the page font for that item.
- `size` is in pt (raw px). `lock: true` keeps it exactly; without it, the script may shrink to 75%.
- `leading` is the line pitch / size.
- `width` is the target width of the widest line (raw px). By default it is the original block's width.

**Area and position**
- `area: "box"` lays text out in the box grown by `gx`/`gy` instead of the flood-filled bubble. Use it for text over art, gradient bubbles, or when the flood fill escapes.
- `free: true` (in `free_items`) is text with no bubble and implies `area: "box"`.
- `gx`/`gy` grow the area (raw px). `margin` is the distance to the bubble wall in flood-fill mode.
- `cx`/`cy` set the exact centre (raw px). `dx`/`dy` are an optical nudge.
- `centre` (0–1) runs from the raw lettering's centre to the bubble's centre.

**Layout**
- `shape`: `"oval"` (default) or `"box"`.
- `align`: `"left"` / `"right"`, for notes.

**Style**
- `color`: `[r,g,b]`.
- `bold`: faux bold on the whole text.
- `markcolor`: `[r,g,b]` colour of the `*…*` runs. Keep quotes outside the `*` unless they share the colour.
- `stroke`: `{"size": 2, "color": "#ffffff"}` (raw px).
- `shadow`: `{"color", "opacity", "angle", "distance", "size", "blend"}` (Capishot dropShadow, raw px).
- `bevel`: bevelEmboss.
- `tracking`: in 1/1000 em.

**Transform**
- `rotate`: degrees, − rises to the right.
- `skew`: degrees.

Every block is centred on **one axis**. Capishot's compile ignores per-line indents, so no per-line offsets are used.

## Tools

Run them from `D:/biblioteca`. Paths are relative to `MANGA_ROOT` (default `D:/biblioteca/sbr2`); the env vars `CH` (default `vol1/c001`) and `LANG_T` (default `es`) pick the chapter and language.

```
P=/d/mangas/_ai/venv/Scripts/python.exe
K=.claude/skills/manga-type/scripts
```

**Rendering**
- `bash $K/tp.sh p030`
  - Renders one page: PSD + PNG through Capishot (WSL Ubuntu, `capishot/target-linux/capishot-cli`).
  - Prints `size (orig) N lines  line / line…` per item.
  - Writes `sbr2/_work/view.jpg` (raw | ours).
  - Add `--preview` for a quick PIL-only preview (`_work/prev_<pg>.png`) without Capishot.
  - **Always grep the output for `fit`.** On `does not fit: …` the script stops before Capishot and **the old PNG stays**.
- `$P $K/retype.py es vol1/c001 [pages] [--upto pNNN] [--all] [--dry]`
  - Re-renders, serially, the pages whose clean or JSON is newer than the PSD/PNG. Use it when the cleans or upscales change.
  - Writes `_work/retype/<pg>.jpg` (raw | ours) for checking.
  - It does not skip PSDs the user edited by hand. Run `capikoma.py psd` first and leave those pages out (see Capikoma below).
- `$P $K/typeset.py <lang> <ch> <pg> --layout [--json draft.json]`: layout only, no drawing (see Capikoma below).

**Building JSONs**
- `$P $K/autobox.py p031`: the raw vs clean difference (what was cleaned) becomes numbered boxes (`_work/ab_<pg>.png`) plus one item skeleton per block. Fix any split or merged blocks by eye.
- `$P $K/whitestroke.py p031 [--dry]`: adds a white stroke to items in white bubbles.
- `$P $K/fontmatch.py mask.png '[[y0,y1,"TEXT"],…]' out`: ranks fonts against a mask of the original lettering.
- `PYTHONIOENCODING=utf-8 $P /d/mangas/.claude/skills/manga-type/scripts/jset.py vol1/c002 p085 4 size=14 lock=true 'text="¡LO\nVIERON!"' cx=421`, run from `sbr2`: sets keys on `items[idx]` (`f<n>` targets `free_items[n]`). Values are JSON; `key=DEL` removes the key.

**Checking and measuring**
- `$P $K/crop.py p054 x0 y0 x1 y1 [out]`: raw (4x) | ours crop in raw px, written to `_work/view.jpg`. This is the main visual check.
- `$P $K/itemgrid.py p053 0 1 2 pad=10 h=400`: raw | ours per item in `_work/grid_items.jpg`. Crops can cut the context, so confirm with `crop.py`.
- `$P $K/edgecheck.py p030 [min_clear]`
  - Gives each item's clearance to the bubble outline and the outline pixels covered.
  - `BAD out=` is often a false positive on joined, gradient or yellow bubbles (p026, p030, p040, p042); check those by eye.
  - It skips free text, so check that by eye too.
- `$P $K/edgecut.py [px]`: lists pages whose text touches the page edge. It must print nothing.
- `$P $K/bubgeo.py p031 0`: bubble-interior centroid, width/height and tilt. The flood fill fails on gradient bubbles (it returns the whole page); measure those by eye with `crop.py`.
- `$P $K/inkfit.py p024 2`: margins from our ink to the bubble walls, plus the suggested dx/dy.
- `$P $K/rawink.py p020 3 [dark] [our]` / `$P $K/redfit.py p053 [items] [dark] [t=r,dg,db] [c=r,g,b,tol]`: centre, length, angle and colour of the raw lettering vs ours. Use them to tune `cx`/`cy`/`size`/`rotate`.

## Capikoma (review app, replaces the old visor)

The user reviews and corrects pages in **Capikoma**, at http://127.0.0.1:7879/capikoma/. The code is in `D:/biblioteca\capikoma` (private repo github.com/ChoqueCastroLD/capikoma).
- `D:/biblioteca/visor.html` and `_work/visor.py` are retired. Don't use them or regenerate them.
- Capikoma shows raw / clean / upscale / each language side by side. The user moves text, edits it, leaves notes, and approves pages there.
- Its state lives in `<project>/.capikoma/`. Use `$P $K/capikoma.py` to read and update it. `<project>` is the folder under `D:/biblioteca`, e.g. `sbr2`.

**Notes.** The user marks problems with a box and a comment. These are your to-do list.
- At the start of every job, and before you call a chapter done, run `$P $K/capikoma.py notes <project> <ch>`. It lists the open notes with their region in raw px and the layer they were drawn on (`es`/`en`/`pt` = that language's type, `clean`/`up` = the clean, `raw`).
  - "en los 3 idiomas" / "en todas las páginas" means fix every language or page it names, not only the one the note sits on.
- When a note is fixed and checked, run `capikoma.py done <project> <id> "<qué se arregló>"` (short, in Spanish). Use `capikoma.py dismiss <project> <id> "<por qué>"` only if it is not a real defect. Never delete notes.
- Clean defects in a note (leftover letters, "mal cleaneado") go to the cleaner. Reply with what you passed on.

**Approval.** `capikoma.py review <project> <ch>` shows each page and language as `review` or `approved`.
- Only the user approves. Never write `approved` yourself.
- `approved` in every language is the human-review gate for publishing (EN/PT are part of every chapter; all languages go live together).
- After you change an approved page, tell the user it needs another look.

**Hand-edited PSDs.** Run `capikoma.py psd <project> <ch> [page] [lang]` before any re-render.
- It lists PSDs the user retouched by hand after the last render.
- For those, only compile PSD → PNG. Never re-render them from the JSON.
- `retype.py` does **not** check this, so run `capikoma.py psd` before `retype.py` and leave those pages out.

**History.** Saves made in Capikoma keep the previous version so they can be restored. Your edits to the JSONs on disk don't.
- Before you overwrite an existing page JSON, run `capikoma.py snap <project> <ch> <pg> type_<lang>`, so the user can undo it from Capikoma.
- Capikoma picks up changes to the files right away. A stale render shows up there in yellow.

**Exact preview.** Capikoma's text editor calls `typeset.py <lang> <ch> <pg> --layout [--json draft.json]`.
- It prints one JSON line with each item's final lines, font, fitted size, colour, stroke and baselines in raw px, or `{"list","i","error"}` when the item does not fit.
- It draws and writes nothing (about 1 s per page), so you can also use it to check a draft before a full render.

## Per-page flow

0. Check Capikoma first:
   - `capikoma.py notes <project> <ch>` for open notes on this page;
   - `capikoma.py psd <project> <ch> <pg>` for a hand-edited PSD;
   - `capikoma.py snap …` before you overwrite an existing JSON.
1. Run `autobox.py` to get the boxes, then write the JSON. Translate with the glossary in mind, write the breaks by hand following the raw's rhythm, and set fonts and styles from the raw's emotion. For a page with no text, use `"items": []`.
2. Run `tp.sh <pg>`. If it says "does not fit":
   - adjust `width`, `gx`/`gy`, or `area: box` + `cx`/`cy`;
   - otherwise rebreak the lines;
   - only then lower `size`.
3. **Check the final PNG, not the preview**, item by item with `crop.py` (raw | ours), **at full resolution**:
   - Whole-page or side-by-side thumbnails are not a review: on c004 every one of the user's 13 notes was visible in a crop and invisible in the 2000 px comparisons.
   - size and weight as in the raw;
   - optical centring;
   - no contact with the bubble border, panel lines or page edge;
   - correct colour, rotation and emotion.
   - the font looks like the raw's lettering (not a system-looking sans);
   - free text clears every panel line;
   - no source-language lettering left in the raw without an item (balloon SFX included).
   - Then run `edgecheck.py` and `edgecut.py`, and look at every flagged item.
4. Fix and render again until it is clean. Report clean defects without touching them: squares, seams or streaks behind a text in a gradient bubble are clean defects (c004 p148-p149), even when they were there before.
5. Show raw | ours to the user, then move to the next page. If the page answered a note, close it with `capikoma.py done`.
6. When the chapter is done:
   - run `edgecut.py`;
   - list the pages in `type_es` against the raw (none missing, nothing extra);
   - run `capikoma.py notes <project> <ch>` again; it must show no open note of yours;
   - give a final short report: what changed, clean defects for the subagent, and anything left for the user to decide.
   - The user then reviews and approves the chapter in Capikoma.

## EN / PT versions

Translated from **our** Spanish (`type_es`), never from the raw, with `_work/glosario_en.txt` / `glosario_pt.txt`.

- Texts live in `_work/tr_<ch>_<lang>.py` (page -> list of texts, items then free_items). `build_lang.py <lang> <vol/ch>` copies the ES JSONs with those texts; per-item layout overrides go through `_work/ljset2.py` (logged in `_work/ov_<ch>_<lang>.json`, restored with `ljset.py <lang> <ch> --reapply` after a rebuild).
- `build_lang.py` rewrites **every** JSON of the chapter, so every render looks stale afterwards. Rebuild only when a text changed, and restore the old mtime of the JSONs that did not change.
- **Translate the meaning in context, not word for word.** c004 p140-p141 "Rompí el hielo" (Steel's joke, about the comments in the previous balloon) is "rompieron el hielo" / "they broke the ice" / "quebraram o gelo". Read the balloons around it before translating a line.
- **Don't inherit the Spanish blindly.** The ES may carry an old mistake (wrong font, text over a panel line, a word the glossary changed later: c004 "BOLA DE ACERO" → "STEEL BALL"). Fix it in ES and in every language.
- **Keep each line no wider than the Spanish one** and the same number of lines or fewer. EN and PT lines that came out wider than the ES are what touched balloon and panel edges on c004 (p138-p139, p140-p141, p146-p147, p148-p149). PT runs longer: prefer shorter synonyms ("NÃO HÁ", "COM LICENÇA", "DE IR EM FRENTE") before shrinking.
- English in balloons of the raw (sound words included) is translated in ES and PT and retypeset in EN (see the SFX rule).
- Fonts without Ã/Õ/Ç/Ê take the substitute in `build_lang.py` only for that item; check the PT render of those items.
- Review EN and PT with the same full-resolution crops as ES: one page in three languages is three reviews.

## Capishot notes

- The Windows build doesn't compile (missing Windows SDK), so use the Linux build in WSL. Fonts are copied to WSL `~/xdg/fonts` (`XDG_DATA_HOME`).
- `typeset.py` writes `_work/capishot_<pg>.sh` (the CLI calls) and runs it; read it to debug.
- Commands used:
  - `type.create`;
  - `type.edit` with `runs` (fauxBold and colour per run);
  - `layer.layerStyle.stroke`, `layer.layerStyle.dropShadow` and `layer.layerStyle.bevelEmboss`;
  - `edit.transform` (rotate and skew);
  - `compile` (PSD to PNG).
