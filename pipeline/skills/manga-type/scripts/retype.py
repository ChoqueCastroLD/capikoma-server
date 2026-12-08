"""Re-typeset pages whose clean (or JSON) is newer than their typeset output, one page at a time.
retype.py <lang> <ch> [page ...] [--upto pNNN] [--all] [--dry]     (root = $MANGA_ROOT or D:/biblioteca/sbr2)
  default: every page with a type_<lang>/<ch>/<page>.json whose cleans_upscaled (or cleans) webp or JSON is newer
  than its .psd/.png (or the .psd/.png is missing).  page args = only those pages; --all = every JSON page (forced);
  --upto pNNN = skip pages after pNNN; --dry = list what would run.
  Each page runs typeset.py (PSD + PNG via Capishot), then writes <root>/_work/retype/<page>.jpg = raw | result at raw
  size for checking.  Stops nothing on error: failures are listed at the end (exit 1)."""
import sys, os, glob, subprocess, cv2, numpy as np

ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
args = [a for a in sys.argv[1:] if not a.startswith('--')]
flags = [a for a in sys.argv[1:] if a.startswith('--')]
lang, ch, only = args[0], args[1], args[2:]
upto = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == '--upto'), None)
if upto in only: only.remove(upto)
OUT = f'{ROOT}/type_{lang}/{ch}'
mt = lambda p: os.path.getmtime(p) if os.path.exists(p) else 0
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def clean_of(pg):
    return next((p for p in (f'{ROOT}/{d}/{ch}/{pg}.webp' for d in ('cleans_upscaled', 'cleans')) if os.path.exists(p)), None)


def stale(pg):
    out = min(mt(f'{OUT}/{pg}.psd'), mt(f'{OUT}/{pg}.png'))
    return max(mt(clean_of(pg) or ''), mt(f'{OUT}/{pg}.json')) > out


pages = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{OUT}/p*.json'))
if only: pages = [p for p in pages if p in only]
if upto: pages = [p for p in pages if p <= upto]
pages = [p for p in pages if clean_of(p) and ('--all' in flags or only or stale(p))]
print('pages:', ' '.join(pages) or '(none stale)')
if '--dry' in flags or not pages: sys.exit()

ts = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'typeset.py')
os.makedirs(f'{ROOT}/_work/retype', exist_ok=True)
fail = []
for pg in pages:  # serial: one page at a time
    print(f'== {pg}', flush=True)
    r = subprocess.run([sys.executable, ts, lang, ch, pg], capture_output=True, text=True, encoding='latin1')
    log = (r.stdout + r.stderr).strip().splitlines()
    if r.returncode or not os.path.exists(f'{OUT}/{pg}.png') or mt(f'{OUT}/{pg}.png') < mt(clean_of(pg)):
        fail.append(pg); print('\n'.join(log[-5:])); continue
    raw = rd(f'{ROOT}/raw/{ch}/{pg}.jpg')
    a = cv2.resize(rd(f'{OUT}/{pg}.png'), (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    v = np.vstack([raw, a]) if raw.shape[1] > raw.shape[0] else np.hstack([raw, a])
    cv2.imencode('.jpg', v)[1].tofile(f'{ROOT}/_work/retype/{pg}.jpg')
    print(f'   ok -> {OUT}/{pg}.psd/.png  check: _work/retype/{pg}.jpg')
if fail: print('FAILED:', ' '.join(fail)); sys.exit(1)
