#!/usr/bin/env python3
"""Fonts for Capishot, from <root>/fuentes:

- the server's capishot-cli finds fonts by family name in $XDG_DATA_HOME/fonts: <root>/.xdg/fonts is a flat folder
  of relative links to every font (works on the host and in the container);
- Capishot in the browser loads fonts on demand from `fonts/manifest.txt` next to its page (craft-fonts format,
  `family | style | file | scripts | licence | licence file | sha256 | source`): <root>/fuentes/manifest.txt, served by
  Capikoma at <base>/fonts/manifest.txt, with each file as `fonts/<path under fuentes>`.

A scan's own library (any member with `puedeUsar` uploads to it; only that scan's works see it) is
<root>/fuentes-scans/<scan>: its manifest there (files as `fonts/.scan/<scan>/<path>`, which Capikoma adds to the common
one for the scan's people), and <root>/.xdg-scans/<scan>/fonts for the server's renders of the scan's works (links to
the common fonts and to the scan's, the jobs' and sessions' $XDG_DATA_HOME).

    fonts.py <root>               refreshes both
    fonts.py <root> --scan <id>   refreshes a scan's
"""
import os, sys

EXTS = ('.ttf', '.otf', '.ttc', '.otc')


def refresh(root):
    src, dst = os.path.join(root, 'fuentes'), os.path.join(root, '.xdg', 'fonts')
    os.makedirs(dst, exist_ok=True)
    want = {}
    for d, _, files in os.walk(src):
        for f in sorted(files):
            if f.lower().endswith(EXTS) and f not in want:
                want[f] = os.path.relpath(os.path.join(d, f), dst)
    have = set(os.listdir(dst))
    for f in have - set(want):
        os.unlink(os.path.join(dst, f))
    for f, rel in want.items():
        p = os.path.join(dst, f)
        if f in have and os.path.islink(p) and os.readlink(p) == rel:
            continue
        if f in have and os.name == 'nt' and not os.path.islink(p):  # (a copy made before)
            continue
        if os.path.lexists(p):
            os.unlink(p)
        link(rel, p)
    return len(want)


def link(rel, p, folder=False):
    """A symlink `p` to `rel`; on a Windows PC without the right to make one, a junction (folders) or a copy (files)."""
    try:
        os.symlink(rel, p, target_is_directory=folder)
    except OSError:
        if os.name != 'nt':
            raise
        to = os.path.normpath(os.path.join(os.path.dirname(p), rel))
        if folder:
            import _winapi
            _winapi.CreateJunction(to, p)
        else:
            import shutil
            shutil.copyfile(to, p)


def family_style(path):
    """The typographic family (name ID 16, else 1) and subfamily (17, else 2), as Capishot registers them."""
    from fontTools.ttLib import TTFont, TTCollection
    f = TTCollection(path).fonts[0] if path.lower().endswith(('.ttc', '.otc')) else TTFont(path, lazy=True)
    name = f['name']
    get = lambda *ids: next((str(name.getName(i, *pe) or '') for i in ids for pe in ((3, 1, 0x409), (1, 0, 0)) if name.getName(i, *pe)), '')
    return get(16, 1).strip(), get(17, 2).strip() or 'Regular'


STYLE_SUFFIXES = ['ExtraLight', 'UltraLight', 'ExtraBold', 'UltraBold', 'SemiBold', 'DemiBold', 'Hairline', 'Regular', 'Medium',
                  'Light', 'Black', 'Heavy', 'Roman', 'Book', 'Thin', 'Bold', 'Demi']


def ps_family(ps):
    """The family Capishot guesses from a PostScript name (text crate, guess_from_postscript): what a PSD's type
    layer asks the browser's served fonts for. "AvenirNextRoundedW01-Bold" -> "Avenir Next Rounded W01"."""
    if '-' in ps:
        pro, style = ps.rsplit('-', 1)
        if style.lower() in ('it', 'italic', 'oblique') and '-' in pro and pro.rsplit('-', 1)[1].lower() in [x.lower() for x in STYLE_SUFFIXES]:
            pro = pro.rsplit('-', 1)[0]
    else:
        pro = ps
        for suf in ('MT', 'PS'):
            pro = pro[:-len(suf)] if pro.endswith(suf) else pro
        for suf in ('Italic', 'Oblique'):
            if pro.endswith(suf) and pro != suf:
                pro = pro[:-len(suf)]; break
        for suf in STYLE_SUFFIXES:
            if pro.endswith(suf) and pro != suf:
                pro = pro[:-len(suf)]; break
    extra = ' Pro' if pro.endswith('Pro') else ' Std' if pro.endswith('Std') else ''
    fam = pro
    for suf in ('MT', 'PS', 'Std', 'Pro'):
        fam = fam[:-len(suf)] if fam.endswith(suf) else fam
    out = ''
    for i, c in enumerate(fam):
        if i and c.isupper() and (fam[i - 1].islower() or (i + 1 < len(fam) and fam[i + 1].islower() and fam[i - 1].isupper())):
            out += ' '
        out += c
    return out + extra


def manifest(root):
    src = os.path.join(root, 'fuentes')
    return manifest_of(src, 'fonts/', os.path.join(src, 'manifest.txt'), 'fuentes')


def scan_dir(root, scan):
    return os.path.join(root, 'fuentes-scans', str(int(scan)))


def scan_refresh(root, scan):
    """A scan's manifest and its render folder (see above). -> fonts in its manifest."""
    src = scan_dir(root, scan)
    os.makedirs(src, exist_ok=True)
    fonts = os.path.join(root, '.xdg-scans', str(int(scan)), 'fonts')
    os.makedirs(fonts, exist_ok=True)
    for name, to in (('comun', os.path.join(root, '.xdg', 'fonts')), ('scan', src)):
        p, rel = os.path.join(fonts, name), os.path.relpath(to, fonts)
        if os.path.islink(p) and os.readlink(p) == rel:
            continue
        if os.path.lexists(p):
            os.unlink(p)
        link(rel, p, folder=True)
    return manifest_of(src, f'fonts/.scan/{int(scan)}/', os.path.join(src, 'manifest.txt'), f'scan {int(scan)}')


def manifest_of(src, prefix, out, source):
    import hashlib
    lines = ['# Fonts of the library for Capishot in the browser (made by pipeline/psd/fonts.py; do not edit)',
             '# family | style | file | scripts | licence | licence file | sha256 | source']
    seen = set()
    for d, _, files in sorted(os.walk(src)):
        for fn in sorted(files):
            if not fn.lower().endswith(EXTS):
                continue
            p = os.path.join(d, fn)
            try:
                fam, sty = family_style(p)
            except Exception:
                continue
            rel = os.path.relpath(p, src).replace(os.sep, '/')
            if not fam or (fam, sty) in seen or any(c in rel for c in '|\\?#:'):
                continue
            seen.add((fam, sty))
            sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            lines.append(f'{fam} | {sty} | {prefix}{rel} | Latn | - | - | {sha} | {source}')
            # the family a PSD asks for when it only knows the PostScript name, if it isn't the font's own: the
            # browser fetches the file under that name, then finds the face by its PostScript name
            try:
                from fontTools.ttLib import TTFont
                ps = TTFont(p, lazy=True, fontNumber=0)['name'].getDebugName(6) or ''
            except Exception:
                ps = ''
            alias = ps_family(ps) if ps else ''
            if alias and alias != fam and (alias, sty) not in seen:
                seen.add((alias, sty))
                lines.append(f'{alias} | {sty} | {prefix}{rel} | Latn | - | - | {sha} | {source}')
    open(out + '.tmp', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    os.replace(out + '.tmp', out)
    return len(lines) - 2


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('CAPIKOMA_ROOT', '/data')
    if len(sys.argv) > 3 and sys.argv[2] == '--scan':
        print(scan_refresh(root, sys.argv[3]), 'fonts in the scan\'s manifest.txt')
        sys.exit(0)
    print(refresh(root), 'font links,', manifest(root), 'fonts in manifest.txt')
