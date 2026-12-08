# Pipeline: skills, herramientas y flujo de trabajo

Capikoma es la interfaz; el trabajo real lo hacen estas herramientas (Python) y los agentes que siguen los skills.

**Esta carpeta es la copia única.** En la máquina de trabajo, las rutas de siempre son enlaces (junctions) hacia aquí,
así que editar en un lado es editar en el otro:

| Ruta de trabajo | Apunta a |
|---|---|
| `D:/biblioteca\.claude\skills\manga-clean` | `pipeline/skills/manga-clean` |
| `D:/biblioteca\.claude\skills\manga-type` | `pipeline/skills/manga-type` |
| `D:/biblioteca\skills\manga-sfx-cleanup` | `pipeline/skills/manga-sfx-cleanup` |
| `D:/biblioteca\_upload_tools` | `pipeline/upload` |

Para recrear un enlace: `cmd /c mklink /J D:/biblioteca\_upload_tools D:/biblioteca\capikoma\pipeline\upload`.

## Contenido

- `skills/manga-clean/`: limpieza de diálogos (máscaras por formas, relleno de globo / LaMa) y upscale
  (MangaJaNai). `SKILL.md` tiene las reglas; `scripts/` las herramientas (`pg.py`, `check.py`, `upscale.py`, …).
- `skills/manga-type/`: typeo como capas de texto editables en PSD (Capishot en WSL) más PNG. `typeset.py` es
  el motor (también tiene `--layout`, que usa el editor de texto de Capikoma); `capikoma.py` lee y actualiza el
  estado de Capikoma (notas, aprobaciones, PSD retocados, historial); `build_lang.py` arma EN/PT a partir del
  JSON en español; `jset.py` cambia valores sueltos de un ítem.
- `skills/manga-sfx-cleanup/`: borrado de onomatopeyas con ComfyUI (Anima LLLite), solo si se pide.
- `upload/`: publicación en Capibara (`make_fichas.py` → `to_webp.py` → `validate.py` → `upload_chapter.py`;
  `replace_page.py` para corregir una página ya subida) y la auditoría de un capítulo (`audit_langs.py`,
  `review_crops.py`). La clave se lee del archivo que diga `CAPI_KEY_FILE` (por defecto `D:/biblioteca\.capi_key`; en
  el servidor `<biblioteca>/.capi_key`), nunca va en el código. Runbooks en `../docs/runbooks/`.
- `tools/ds.ps1`: subdelegar tareas al harness de DeepSeek (clave en `D:/biblioteca\.deepseek_key`).
- `tools/iopaint/`: instalación local de IOPaint (opcional).
- `sync-knowledge.sh`: copia la memoria de los agentes a `../knowledge/`.

## Flujo de un capítulo (desde 2026-10-25: un PSD por página)

Todo el trabajo de una página vive en **un solo PSD** hecho con Capishot: `pages/<vol>/<cap>/<página>.psd`, con los
grupos `base` (`raw`, la raw escalada), `clean`, `lang_es`, `lang_en` y `lang_pt` y capas `fragment_N_K` en orden de
lectura manga. No hay JSON de typeo ni carpetas `cleans/`, `type_xx/`. Fuera de los PSD solo vive `rules.yaml`
(opciones de la obra, reglas de traducción, fuentes por situación y glosario); lo demás es estado de Capikoma en `.capikoma/`. La especificación completa está en
[`../docs/psd-unico.md`](../docs/psd-unico.md); la herramienta es [`psd/page.py`](psd/page.py).

1. **Raw** en `<proyecto>/raw/<vol>/<cap>/pNNN.jpg|png`.
2. **Página nueva**: `page.py auto` (o «Hacer con IA» en Capikoma) escala la raw con Capishot (IllustrationJaNai V3 detail
   en color, MangaJaNai en grises), hace **una** lectura de IA por página (textos, cajas, traducción ES/EN/PT) y el
   resto es código: limpia cada texto (relleno calculado si el fondo es liso, Manga LaMa si hay dibujo) y escribe las
   capas de texto editables con el motor de `typeset.py`. `page.py init` crea solo el PSD con la base.
3. **Corrección en Capikoma**: modo *Texto* (cambiar texto, tamaño, color, negrita, mover, agregar o borrar textos) y
   modo *Limpiar* (dibujar zonas de un fragmento). Cada cambio es un `page.py edit` que modifica el PSD y vuelve a sacar
   las vistas `render/<vista>/…png` (raw, clean, es, en, pt). Antes de guardar se copia la versión anterior al historial.
4. **Revisión y aprobación** en Capikoma, igual que antes (notas, `review.json`). Las reglas de los `SKILL.md`
   (fuentes, bordes, contexto, EN/PT) siguen valiendo: ahora se aplican sobre las capas del PSD.
5. **Publicación**, solo con el visto bueno explícito del usuario: las fichas toman `render/es|en|pt/…png` →
   `to_webp` → `validate` → `upload_chapter`. ES, EN y PT salen juntos.

Las reglas detalladas y las razones detrás de cada una están en los `SKILL.md` y en [`../knowledge/`](../knowledge/README.md).

## Lo que nunca entra al repo

Claves (`.capi_key`, `.anthropic_key`, `.anthropic_workspace`, `.deepseek_key`, `.env`), imágenes de manga
(raws, cleans, PSD, PNG, WebP) ni el estado de la biblioteca (`.capikoma/`). El `.gitignore` lo cubre; revisa
`git status` antes de cada commit.
