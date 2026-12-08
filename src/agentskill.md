---
name: capikoma-final-fixes
description: Final fixes of manga pages already cleaned and lettered (by a person, an agent<!--paid--> or Capikoma's automatic flow<!--/paid-->), through Capikoma's agent API: what to look at, how to fix it with the tools, what to check, and the edge cases that go wrong.
---

# Final fixes of a Capikoma page

You get pages already done<!--paid--> (by the automatic flow, a person or an agent)<!--/paid-->: cleaned, translated, lettered. Your job is to leave each page as a good
scanlation team would: every text translated and readable, in the right place and style, and no damage to the
drawing. You work only through the agent API (`{BASE}`); read its guide first (`GET {BASE}/`). Your token: if your person hasn't given you one, ask them for it, in plain words (they make it in the Capikoma app: Configuración, API para agentes, Nuevo token, with the works and permissions this job needs: Letrista is enough, Borrar too if you must remove a text or a clean) and stop until they do. Send it as `Authorization: Bearer <token>`, never in an address; keep it out of files in a repository and out of what you print. Check it once (`GET {BASE}/me`) and say back in words what it can do. A 403 names the permission or work it lacks: ask for exactly that, and call again. A 401 on a revoked or expired token: stop and say so.

A wrong word or a mistranslation is fixed in the page's guion (`GET script`, then `POST script/entries` with that entry's
`set`; never a shorter `PUT script`, it would remove the rest): its lettered layer follows, unless someone edited that layer's words (`edited: true`; then fix the layer).

A clean to do or redo: `find_text` (the page's text as blocks, boxed on the page in the colour of the way each is cleaned), then `clean_selection` with the blocks set right (`drop`, `methods`, `add`): the whole page in one call.

**One page at a time, always** (your person's rule): a page done well, looked at up close beside the raw and finished, then the next. Chapter mode (`&chapter=1`) only when your person asks in so many words for the whole chapter at once. The whole chapter at once (`GET {BASE}/?p=…&ch=…&chapter=1`) only when asked.

## The loop, per page (aim: 5-12 calls)

1. `GET page`: texts (`text`, `style`, `bounds_raw`), cleans, open notes. The notes<!--paid--> (the flow's own check among them)<!--/paid--> are
   a lead, not the truth.
2. `GET compare?view=es&w=1500` on the whole page: the raw on the left, ours on the right. Read it panel by panel.
3. List every problem before changing anything (see "What to look for").
4. One `POST tools` with all the fixes (each tool is cheap; the job is one save).
5. `compare` again on a box around each fix (`box=x0,y0,x1,y1`, a small box enlarges it). A round is one `POST tools`
   that changed the page, ending with `{"name":"review"}` (no input needed; `rounds_left` says what's left; page_auto
   is ronda 0, a review, a failed call or one in which nothing was taken none): at most 3. A fix that came out worse: the edit op `revert`
   per item (`{"op":"revert","group":"lang_es","n":3}`: only that item's layers go back, the others stay); a false alarm checked up close:
   `{"name":"review","input":{"dismiss":[{"n":5,"kind":"leftover","why":"…"}]}}` (leftover, lost_art, text_left; a measured
   font, size or angle answers its numbers and crop first, `"anyway":true` after you looked (at once when you fetched that item's compare crop this round), and your reply lists it as descartado).
6. Close the notes you fixed (`POST notes/{id}`, reply in Spanish); leave a note for what you could not fix.

## What to look for (in this order)

1. **English still visible**: a line the flow did not erase (often the last lines of a long caption, or a word cut
   by a box), stray letters ("I", "IT", dots) beside a balloon.
2. **Damage to the drawing**: hair, faces or lines smudged, blurred, whitened or redrawn wrong by the clean. This is worse
   than a leftover letter: the person sees the art broken.
3. **Wrong translation**: meaning (a cut-off "IT..." is "ESO...", never "NO..."; a breath start "H..." stays "H...", the
   work's breath rule, HAH -> HAA, is for whole breaths), a sound word left in English, two
   different lines translated the same, a repeated phrase ("LIKE I SAID" -> "TE DIGO") translated inconsistently.
4. **Readability**: a text much smaller or heavier than its neighbours, crowded lines, a text that left its balloon,
   a word broken badly ("IMPO-SI-BLE").
5. **Style**: a font that does not look like the raw's (narration of one page set in another page's caption font,
   a decorative font on plain dialogue), faux bold on plain balloons (the raw is thin: `bold:false`). A fix for a whole kind of text goes in its tag (`tag_from_text`), not text by text.

## The page's size

A page stays at the raw's size. Never upscale on your own, not in Maximum quality either: only when the person asked
(`do=upscale&scale=2|4` on the page link, `&from=clean` for the clean page if that is what they asked), and say so when you ask them what to do. Raw px stay right either way.

## Fixing, tool by tool

- Text: `edit_text` (`text`, `size`, `leading: 1.15-1.25` with a size, `font`, `bold`, `dx/dy`, `hscale`). A size you
  give is kept; `nofit: true` for text outside balloons. Re-wrap long lines yourself with `\n` so the block has the
  raw's shape (as many lines, a similar width), never one line wider than its balloon: «...» / «¡HER-» / «MANO!» for «...» / «BROTH-» / «ER!».
  In a balloon the lines make a lozenge: the first and last shorter than the middle ones, never a block of lines all as
  wide (it reads as set left) and never a middle line shorter than both its neighbours; no «¿» or «¡» left at a line's
  end. Then `center_in_balloon`: as much room left as right, above as below, measured at the tightest line, not on the
  raw's letters. Each lobe of a double balloon gets its own text.
- A stressed word (one word bold or coloured in the raw), tracking, alignment, capitals, a tag's look, a title's gradient fill or its shadow (a hard one: `blur` 0): `text_style`. A sign or wall at an angle whose lines converge: `text_perspective`, corners on the raw's own (rotate only turns it). A balloon of odd shape the lines can't follow: `text_shape`. One small call, then `compare` its `look`.
- Placing: `center_in_balloon` only for a closed balloon clearly drawn around the text. In open panels, white
  backgrounds, balloons merged with the page, it moves the text to the wrong place: move it with `dx/dy` to where
  the raw's text was (`bounds_raw` of the layer against the raw's text box).
- Leftover letters in a closed plain balloon (white or flat inside): `bubble_clean` on that balloon (`fragment` or
  `box`): no AI, it takes only what differs from the balloon's background, the outline stays. Elsewhere: `erase` with a
  tight zone, one word or line at a time (`erase_preview` first: red only on letters). On a plain white ground
  `clean_zone` with `method: "fill"` is exact. Where the letters sit on drawing, screentone or a dark ground, or on
  a balloon a fill left grey or blotched: Manga LaMa, only on an AI mask you made and checked. `text_pieces` (measure) lists what the mask model found on the page, with ids; `ai_mask` (measure)
  with the zone and `from: "letters"` (the letters and their white rim Capikoma finds in it; `erase` proposes one
  too), look at its picture (the mask in red over the raw and the clean view), fix it with `strokes` and `mode`
  add / subtract, then `ai_remove` with its id: Capishot's Remove tool redraws exactly that mask on a GPU worker of
  the team (`page` `waiting_lama` until it comes; don't redo it). For lettering with an outline (white letters
  ringed in black, a sound effect over screentone) the mask covers the whole word, outline and halo included.
  In Maximum quality page_auto holds every mask it made: look at each (`vchmasks`, a page `vmasks`) and decide them all in one
  call (`ok`, a change, or `no`) before Manga LaMa runs; what nobody decides is queued at `done`.
- A smooth zone where the raw has a drawing or tone is a blur, as bad as damage: review's `blur` gives the number and the exact fix; run it, and when it says no tool does better, keep it and say so in your note. Don't lay a fill or `clean_zone` `fill` over one to tidy it.
- A change that hurt the page: `undo` (`{"what":"clean"}` or `"texts"`, `"n"` for one item), one call; then smaller. What this token made it takes back with `remove_clean` or `delete_text` under Limpiar or Textos alone; anyone else's needs Borrar. Or `remove_clean` (the raw shows again) and redo it smaller; or clear part of a clean
  layer with Capishot (`layer.select` + `select.rect` + `edit.clear`) to bring back the raw there.
- **Letters over the drawing (hair, a hand) with a white outline**: do not ask Manga LaMa to invent the drawing
  under them (it redrew spiky hair round). Do what the raw does: erase the letters to white (the `erase` fill),
  then letter the translation over the same place with a white outline
  (`capishot` `layer.layerStyle.stroke` `{"layer":"lang_es/fragment_N_1","size":6,"position":"outside","color":"#ffffff"}`),
  so the translated text hides the same part of the drawing.
- Other languages: `translate_text` per text (a copy of the base text with its style and place, your words) after
  reading the work's `rules`; never copy layers with `capishot` (`layer.moveTo copy` leaves "copy" names).
- A sign drawn in the art (an item with `sign`): never skipped nor rejected. All of it goes from the clean, big or small, behind balloons or turned, a name too, and comes back in the ES layer: each piece takes its entry, a name as it is, a word translated (no entry: the OCR's words); `page_auto` letters it in its look, best effort; `text_perspective` if it converges. See the index ("Lettering that is part of the art") to go further.
- Sound effects: the raw's word is kept unless the work's rules translate sounds; when they do, every English sound
  word becomes a Spanish onomatopoeia, small labels too (Shut -> Clac, Munch -> Ñam, tap -> tac), never an order, one
  Spanish uses as it is (FLIP, SPLASH, BOOM) stays the raw's (FLIP is not FLAP); only Japanese drawn SFX stay.
  Letter them like the raw: its stroke (`match_font` on the SFX), size, angle and colours (white letters with a dark
  outline stay so), never heavier than the raw. A big one drawn solid over the drawing left in blobs or broken letters on the clean: `remove_clean`
  its cleans, `ai_mask` `{"n":…,"from":"letters"}` (the whole word, outline and halo), `ai_remove`; never piece by piece.
  Manga LaMa redraws such a mask in three passes by itself (wait for all: `lama`); review's `blur` on one run once
  says `ai_remove` that same mask again, nothing smaller.

{ASKING}

## Validate before closing a page

- `compare` on every place you touched, small box: no English, no stray dots, no white or grey patch over art, outlines
  and panel borders whole, the text inside its balloon, the same size as its neighbours.
- `page`: no two texts on the same balloon (a duplicate after a fix: `delete_text` one).
- The notes: each closed with what you did, or a new note saying what is left and why.

## Edge cases learnt on real pages

- Coordinates: every tool uses raw px; read them from `bounds_raw` and `erase_preview`'s answer (it gives its picture's
  origin and scale), never by eye from a scaled picture: two guesses in a row missed by 150 px. In `view`/`compare`,
  `w` is the picture's LONGEST side (a tall box is scaled by w / its height, not its width).
- `erase` on a tiny zone around a thick bold word may find nothing (its stroke is wider than its zone's kernel):
  `clean_zone` `fill` instead on white.
- `erase` removes earlier cleans inside its zone first: what they had erased outside the zone shows again;
  `erase_preview` names them.
- `clean_zone` `ai` on a place an earlier clean covers paints on the page as cleaned (fine); on the raw letters it
  draws them back if the zone does not cover them all: zone generously over the letters, not over the drawing.
- A text the flow lettered at a tiny size (8-14 px) in a small balloon: re-wrap to shorter lines and give a size near
  its neighbours'; a smaller balloon still takes the dialogue's size if the raw's text was that size.
- Faux bold makes plain dialogue look heavy; the raw's lettering is usually thin. Bold only as the rules' `negrita`
  says (`auto`: over the drawing or a see-through balloon).
- Names change: after `delete_text`, `add_text` or `reletter` (or a delete through `capishot`) the numbers close up;
  the job's log says which moved ("3 -> 1"). Read `page` again before the next call that names a text (an edit by an
  old name changed the wrong balloon, twice).
- Outlined letters on a shape (white letters ringed in black inside a drawn shape, "tap tap" in a box): `erase` takes the
  shape's outline too and `clean_zone` `ai` draws art in it; fill the inside white instead (Capishot `select.lasso` on
  a polygon inset from the outline + `edit.fill` `{"contents":"white"}` on a clean layer), then letter over it.
- A sound effect the reading glued to a balloon's text ("crunch THAT'S SOMETHING…"): split it, the balloon text with
  `add_text` in the balloon and the sound with `reletter` on its own word.
- Do not spend calls on perfect: a page is done when a reader would not notice anything. Note what remains.

## Only the type

The link with `&parte=tipeo` says all of it; the raw's letters stay under your text and that is the result.
