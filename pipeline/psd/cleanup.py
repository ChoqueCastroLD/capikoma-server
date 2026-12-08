#!/usr/bin/env python3
"""After migration: a page whose PSD is valid and rendered no longer needs its old files.

    cleanup.py <project> ... [--dry]

Per page, when pages/<ch>/<page>.psd exists, its layer tree has no problems and every view in render/ exists:
deletes boxes/, cleans/, cleans_upscaled/ and type_<lang>/ files of that page, and the old JSON entries of its
history. Upload sheets (.capikoma/publish/<lang>/<ch>/ficha.json) are pointed at .capikoma/render/<lang>/<ch>/<page>.png.
Empty folders go.
"""
import glob, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page  # noqa: E402

OLD = ['boxes', 'cleans', 'cleans_upscaled'] + [f'type_{l}' for l in page.LANGS]


def ok(project, ch, pg):
    psd = page.psd_path(project, ch, pg)
    if not os.path.exists(psd):
        return False
    if not all(os.path.exists(page.render_path(project, v, ch, pg)) for v in page.VIEWS):
        return False
    cp = page.cache_path(project, ch, pg)
    if os.path.exists(cp):
        return not json.load(open(cp, encoding='utf-8')).get('problems')
    return True


def main(argv):
    dry = '--dry' in argv
    for project in [a for a in argv if not a.startswith('--')]:
        P = page.proj_dir(project)
        freed, done = 0, 0
        for d in sorted(glob.glob(os.path.join(P, 'pages', '**', '*.psd'), recursive=True)):
            rel = os.path.relpath(d, os.path.join(P, 'pages'))
            ch, pg = os.path.dirname(rel).replace(os.sep, '/'), os.path.splitext(os.path.basename(rel))[0]
            if not ok(project, ch, pg):
                continue
            for o in OLD:
                for f in glob.glob(os.path.join(P, o, ch, pg + '.*')):
                    freed += os.path.getsize(f)
                    if not dry:
                        os.unlink(f)
            h = page.history_dir(project, ch, pg)
            for f in glob.glob(os.path.join(h, '*.json')):
                if not dry:
                    os.unlink(f)
            done += 1
        # upload sheets -> the PSD's views
        for fp in glob.glob(os.path.join(P, '.capikoma', 'publish', '*', '**', 'ficha.json'), recursive=True):
            lang = os.path.relpath(fp, os.path.join(P, '.capikoma', 'publish')).split(os.sep)[0]
            f = json.load(open(fp, encoding='utf-8')); changed = False
            for pgd in f.get('pages', []):
                src = pgd.get('src', '')
                if src.startswith('type_'):
                    parts = src.split('/')  # type_xx/<ch...>/<page>.png
                    new = '/'.join(['.capikoma', 'render', lang] + parts[1:])
                    if os.path.exists(os.path.join(P, new)):
                        pgd['src'] = new; changed = True
            if changed and not dry:
                json.dump(f, open(fp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        if not dry:
            for o in OLD:
                for d, _, _ in sorted(os.walk(os.path.join(P, o)), key=lambda x: -len(x[0])):
                    if not os.listdir(d):
                        os.rmdir(d)
            psdj = os.path.join(P, '.capikoma', 'psd.json')
            if os.path.exists(psdj):
                os.unlink(psdj)
        print(f'{project}: {done} pages, {freed / 1e9:.1f} GB {"would be " if dry else ""}freed')


if __name__ == '__main__':
    main(sys.argv[1:])
