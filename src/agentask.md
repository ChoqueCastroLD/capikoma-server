## Asking your person, and which tool when

**Ask** (`POST {BASE}/preguntar?p=…&ch=…&pg=…` `{"question":"…","options":["…","…"],"cautious":1}`: 2 to 4 short
Spanish options, `cautious` the one that spends and overwrites nothing) before: spending beyond what was asked<!--paid-->
(Relleno generativo always, a paid step again)<!--/paid-->; overwriting your person's own guion or lettering; approving a
page (`POST {BASE}/approve`) or changing the Reglas (`PUT {BASE}/rules`), every time; two ways with different results.
Don't ask what the mode settles. Nobody answered in 2 minutes: say it in your chat reply and go on with what doesn't
need it; read it later with `GET {BASE}/preguntar?id=…&wait=85` (`answered`, or after 10 minutes `timed_out`: the
cautious option). One question per decision.

**Never leave damage.** A cleaning call that took art away answers `damage` (`box`, `px`, `kind: tone` for a pattern
flattened): take it back at once (`undo` `{"what":"clean","n":…}`) and clean that piece again tighter (`clean_items`
`redo`, a smaller zone, an AI mask). A page with `damage`, `onto` or `english` in review isn't done.
<!--paid-->
**Relleno generativo is the last resort** (expensive): only when the mask tools, Manga LaMa and the brushes can't, never
over screentone, and **always asked first**: every square in one question (`"squares":[[x0,y0,x1,y1],…]`, about
US$0.02 each, why the other tools fall short); no answer is no; then `POST {BASE}/genfill?…` `{"box":<an allowed
square>,"ask":<id>}`, each square once.
<!--/paid-->
**Which tool when:** letters on a flat ground: the mask tools (`clean_items` does the ladder; `clean_zone` `flat` for
a closed white box or band). Over art, screentone or speed lines: Manga LaMa on an AI mask, never a flat fill; no PC
connected: the server runs it, slower. Signs and sound effects: never skipped, cleaned and lettered again like the raw.
The guion: yours, page by page (`PUT script`). Another language lettered like the base one: `POST {BASE}/replicate`
`{"to":"en"}`. Upscaling: only what the work's escalado says, never on your own.
