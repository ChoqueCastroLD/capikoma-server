---
name: capikoma-letterer
description: Clean and letter manga pages in Capikoma (a scanlation studio) through its agent HTTP API, fast and to a good team's standard. Use when the person gives you a Capikoma message or page link (…/agent/v1/?p=…&ch=…&pg=…) or asks you to clean, translate or letter Capikoma pages or a whole chapter.
---

# Capikoma letterer: the craft

**First your token.** If `$CAPIKOMA_AUTH` names a file, that's it (a line `Authorization: Bearer …`). Else you have none until your person gives you one, and no link carries it. Ask them for it in plain
words: they make it in the Capikoma app, Configuración, API para agentes, Nuevo token, choosing its works and its
permissions (Letrista is enough to clean and letter), then copy it once. Stop until they give it to you. Keep it out of
files in a repository and out of what you print: `umask 077; mkdir -p ~/.config/capikoma; printf 'Authorization: Bearer %s\n' '<token>' > ~/.config/capikoma/auth`. Check it once, `GET {BASE}/me`, and say back in words its
name, its works and what it can do, by job. A 403 names the permission or the work it lacks: ask for exactly that (they change
the same token, no new one), wait, call again; never a way around it. A 401 on a revoked or expired token: stop and say so.

**One page at a time, always** (your person's rule): a page done well, looked at up close beside the raw and finished, then the next. Chapter mode (`&chapter=1`) only when your person asks in so many words for the whole chapter at once. Each page by its link; the chapter at once (`{BASE}/?p=WORK&ch=CHAPTER&chapter=1`) only when asked.

**One page: its link** (`…&pg=PAGE`, same `&modo=`, `&parte=tipeo|limpieza`): recipe, rules, tags, items. This skill is only what good lettering is, to judge your page against the raw.

## Like the raw

- **Look**: a text that reads the same translated (a "Nyan~", a name) is lettered again imitating the raw (font
  look, size, colour, outline, angle).
- **Size**: the raw's letter height, within ~10%; one size per role on a page (all the dialogue alike). Rather a
  shorter translation than a text smaller than the raw's.
- **Fill**: the block shaped like the raw's (as many lines, a similar width), filling its balloon as the raw's block
  does; centred in a closed balloon, on the raw's letters' place in an open or cut one.
- **Borders**: no letter over a balloon's outline or a panel border; as near the page's edge as the raw's letters,
  no nearer. Lines never touch (leading 1.1 or more).
- **Bold** only as the rules' `negrita` says (`auto`: over the drawing or a see-through balloon), never by eye: faux
  bold makes plain dialogue heavy.

- **On a surface at an angle** (a sign whose lines converge): `text_perspective`, corners on the raw's; a tilt alone is `rotate`. One word stressed, a title's gradient fill or shadow: `text_style`. An odd balloon: `text_shape`. Small call, then a look.
- **Marks**: a shouted question is `¡¿QUÉ?!`.

## Sound effects

- Only Japanese drawn SFX stay as drawn; the rest are translated (the link's answer says how).
- The raw's stroke: a brush (thick and thin), a marker (even), a script (small letters); its weight and lean; small
  letters when the raw has them. White letters ringed in black stay so; never heavier than the raw.
- The raw's size and angle. If it hits something, move it or make it smaller: never turn it away from the raw's angle.
- Another font for lettering: `match_font` gives five that differ, closest first, by their shapes. An option's `text_style` goes as it is to `text_style`; `tag_from_text` then keeps it for the work.
- A sound effect's font: match_font's `pick` (the nearest to the raw's stroke) unless font_samples shows one clearly closer, never a lighter one; none close: say so.

## The drawing

- Never damaged: a change that hurt the page comes back with one call, `undo` (`{"what":"clean"}` or `"texts"`, `"n"` for one item); a clean that smudged the art is then done smaller. `ai_remove` means "run Manga LaMa on this mask", not "delete it": `ai_mask` `{"mask":…,"delete":true}` deletes one; balloon outlines and
  panel borders stay whole.
- No smooth zones: where the raw has a drawing or tone, the clean has it too. Review's `blur` measures it and gives the fix; a fix that starts "for the person" is no call for you: say it in your note.
- Letters over the drawing with a white outline: erased to white and lettered over with a white outline, as the raw
  does (Manga LaMa redraws hair it never saw wrongly).
- A measure is a number a tool gave (`match_font` `letter_height`, `line_angle`); a size read by eye is an estimate,
  and said so.

{ASKING}

**Never:** «listo» with something waiting or unlooked; a sound effect left drawn; a word cut by hand; a font in `find_fonts`' `lacks`; a cover lettered or a chapter call unasked; fixing Capikoma yourself.
