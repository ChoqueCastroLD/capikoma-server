---
name: capikoma-operator
description: Use Capikoma (the web studio for manga scanlation at capichan.com/capikoma, repo ChoqueCastroLD/capikoma) to make, correct, review and publish chapters in ES/EN/PT. Use when asked to work a page or chapter in Capikoma, finish or audit a chapter, publish to CapibaraTraductor, or operate the server (deploy, jobs, credits).
---

# Capikoma operator

Capikoma works one PSD per page in steps: Base → Máscara → Limpieza → Textos (base language) → EN → PT → Revisión.
Every step has one card with its AI action, its hand tools, per-piece fixes, comments, approval and revert. The
full picture is in [`docs/runbooks/flujo-de-una-pagina.md`](../../../docs/runbooks/flujo-de-una-pagina.md); the API
in [`docs/api.md`](../../../docs/api.md). Reply to the user in Spanish, briefly.

## House rules (do not bend)
1. **Never modify Capishot** (the editor): not its repo, worktrees or builds. Integrate from Capikoma's own layer
   (`web/capi-stage.js`, `web/capishot-frame.*`, `scripts/capishot-pin.mjs`) so a newer build can be pinned later.
2. **Publish only with the user's explicit OK for that chapter**, and **ES, EN and PT together**. Creating a
   chapter on Capibara publishes it at once. Technical validation is not approval.
3. **Secrets stay in their files** (`<library>/.anthropic_key`, `.capi_key`, `~/.capikoma.env`, `~/.coolify-api.env`):
   never print, log or paste them.
4. **No live or browser tests**: cheap unit tests (`cargo test`, `node --test web/test/*.test.mjs`,
   `python3 -m unittest pipeline/psd/test_page.py`) and reasoning; the user tests live. Deploy fast, then report.
5. **Never deploy while jobs run** (the restart kills them): check `GET /api/jobs?limit=20&state=active` first.
6. The AI never approves a step. Paid work is charged at 2x cost to the caller's wallet; don't spend credits on
   work the user didn't ask for.
7. Lettering **inside balloons**, signs, map labels and titles are text in every language; only sound effects drawn into the art are left alone.
8. Work serially: one chapter, one page at a time; show what changed.
9. **Apply a fix the user asks for to the whole chapter** (and every language), not just the page they showed, and
   turn every workaround into a Capikoma change (code + unit test + docs, deployed when the queue is empty) so the next
   chapter comes out in one pass.
10. **Look before you claim**: Claude's `check` finds text touching borders and leftover lettering, not text that is
    too small, uneven sizes or a layout that differs from the raw. Check full-resolution crops of ES/EN/PT side by
    side before saying a chapter is done. An automatic pass over a whole chapter can make things worse (box detection
    merged balloons on translucent pages): try it on 2-3 pages, look, then run it on all.

## Which runbook
| Task | Go to |
|---|---|
| A page's step by hand or with AI, comments, revert | `docs/runbooks/flujo-de-una-pagina.md` |
| New work, uploads, rules.yaml, fonts, "Hacer con IA" on a chapter | `docs/runbooks/subir-capitulos.md` |
| Finish a chapter: missing translations, audit, review crops, approval | `docs/runbooks/terminar-capitulo.md` |
| Publish to Capibara: fichas, WebP, validate, upload, verify, record | `docs/runbooks/publicar-capitulo.md` |
| Deploy, data layout, server-side tools, jobs, credits, tests | `docs/runbooks/operar-servidor.md` |

## What the pipeline guarantees now (don't redo by hand, do check it ran)
- Every typed text is kept inside its balloon (`fit`, automatic after any typing; "does not fit" warnings in the log).
- Highlighted words of the base language travel to translations (`highlights`, automatic in translations).
- The reading lists signs, map labels and titles; only art-drawn sound effects stay.
- After translations and `auto all`, Claude's final check leaves one comment per problem on the page (author
  `check`): untranslated lettering, text touching a border, overflow, lost highlight. A chapter is not finished
  while such comments are open. Rerun on demand: `{"op":"check"}` or the step's **Revisar con IA**.

## Quality bar for a chapter (from the user's reviews)
- EN/PT lines no wider than the ES, same number of lines or fewer; shorter synonyms before shrinking.
- No fonts that look like system defaults; titles and captions follow the previous approved chapter.
- Free text never crosses panel or balloon borders. Review with full-resolution crops (`pipeline/upload/review_crops.py`),
  never with page thumbnails; run `pipeline/upload/audit_langs.py` first.
- Translate meaning in context; fix the ES too when it was wrong.
- Clean defects (ghosts, seams, squares behind text) count even if they predate your work.

## Lessons from Your Eyes Only c001 (EN scanlation → ES/EN/PT, 2026-10-27/28)
- **A raw that is already a scanlation** (`obra.idioma_original: en`): OCR (RapidOCR) finds every line; masks are the
  OCR letters plus their faint halo, so translucent boxes clean right. The best EN is the scan's own wording with OCR
  typos fixed (read the page where the OCR is unsure), lettered in our style; translating it back from ES drifts.
- **Lettering style**: size = the scan's letter height, soft bold, 4 px white outline (`obra.negrita`,
  `obra.contorno`, on for new works). Natural translation rules live in page.py `TRANSLATION_QUALITY`.
- **Translations** are laid out again in the base text's place (breaks + biggest size that fit, point text, tight
  leading); a text much smaller than its ES twin is too long: shorten the wording, don't shrink.
- **Fonts**: a text whose font lacks a letter switches to New Wild Words (Latin Anime Ice has no Ã Ç Ê Ô).
- **Titles behind translucent balloons**: copy the raw's composition (see manga-type skill: hscale, fade, outline).
- **Image models** (`genclean`): small zones; Nano Banana and GPT Image refuse sexualized art and the word
  "watermark"; fall back to Manga LaMa + flat fill (`clean` method `whole`) on plain backgrounds.
- **Manga LaMa on a GPU**: the Capikoma app's worker on the user's PCs (its worker in Estudio or Solo yo) (`docs/runbooks/gpu-en-tu-pc.md`); ~1-2 s per fragment
  on an RTX 3060 Ti, GPU-bound: more PCs, not more sessions.

## Where knowledge lives
`knowledge/` (per project and role: Capibara API and work ids, uploader role and chapter history, review lessons).
Add what you learn there, with dates; a key's path, never its value.
