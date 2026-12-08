#!/usr/bin/env python3
"""Builds the page PSDs of whole chapters, one page at a time (the upscale already uses every core).

    batch.py <project>[/<vol/ch>] ...      e.g. batch.py sbr2/vol1/c004 sbr2/vol1/c005 deathnote

A page that already has its PSD is skipped. Pages with old work (type_es JSON or an upscaled clean) are migrated,
the rest start from the raw. One JSON line per page goes to <root>/.capikoma/psd-batch.log.
"""
import json, os, sys, time, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page  # noqa: E402

SKIP = ('credits',)


def chapters(project):
    raw = os.path.join(page.ROOT, project, 'raw')
    out = []
    for d, dirs, files in os.walk(raw):
        dirs.sort()
        if any(f.lower().endswith(page.RAW_EXTS) for f in files):
            out.append(os.path.relpath(d, raw).replace(os.sep, '/'))
    return sorted(out)


def pages(project, ch):
    d = os.path.join(page.ROOT, project, 'raw', ch)
    names = sorted({os.path.splitext(f)[0] for f in os.listdir(d) if f.lower().endswith(page.RAW_EXTS)})
    return [n for n in names if n.lower() not in SKIP]


def main(targets):
    log_path = os.path.join(page.ROOT, '.capikoma', 'psd-batch.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    jobs = []
    for t in targets:
        project, _, ch = t.partition('/')
        for c in ([ch] if ch else chapters(project)):
            jobs += [(project, c, p) for p in pages(project, c)]
    print(f'{len(jobs)} pages', flush=True)
    for i, (project, ch, pg) in enumerate(jobs, 1):
        psd = page.psd_path(project, ch, pg)
        if os.path.exists(psd):
            continue
        P = page.proj_dir(project)
        old = os.path.exists(os.path.join(P, 'type_es', ch, f'{pg}.json')) or os.path.exists(os.path.join(P, 'cleans_upscaled', ch, f'{pg}.webp'))
        t0, rec = time.time(), {'page': f'{project}/{ch}/{pg}', 'mode': 'migrate' if old else 'init'}
        try:
            r = page.cmd_migrate(project, ch, pg, log=lambda *a: None) if old else page.cmd_init(project, ch, pg, log=lambda *a: None)
            rec.update(ok=True, report=r)
        except BaseException as e:  # SystemExit from the page tools carries the message
            rec.update(ok=False, error=str(e) or traceback.format_exc()[-600:])
            if isinstance(e, KeyboardInterrupt):
                raise
        rec['seconds'] = round(time.time() - t0, 1)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        page.chown(log_path)
        print(f"[{i}/{len(jobs)}] {rec['page']} {rec['mode']} {'ok' if rec['ok'] else 'ERROR ' + rec['error'][:200]} {rec['seconds']}s", flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or sys.exit(__doc__))
