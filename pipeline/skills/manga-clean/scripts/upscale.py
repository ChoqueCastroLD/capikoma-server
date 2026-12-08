"""Upscale cleaned pages with MangaJaNai (IllustrationJaNai V3, GPU): cleans/<ch>/ -> cleans_upscaled/<ch>/.
usage: upscale.py <vol/ch> [page ...] [--model detail|denoise|<file>] [--scale 4] [--device 1] [--timeout 900] [--force]
  pages: default = every cleans/<ch>/*.webp that has no upscale yet or whose clean is newer than its upscale
         (--force redoes them all). Default model = 4x IllustrationJaNai V3 detail (keeps linework/texture), 4x output.
root = $MANGA_ROOT (D:/biblioteca/sbr2); MangaJaNai install = $MANGAJANAI (D:/biblioteca/_ai/mangajanai: app/, backend/).
Runs the app's own backend (run_upscale.py) on lossless PNG staging copies. Spreads (wider than tall) go as two
halves overlapping OV px (a 4x spread does not fit the backend's RAM: MemoryError / hang) and are stitched back.
Every result is checked to be exactly scale x the clean, then written once as WebP q90 into cleans_upscaled
(a failed or partial run never leaves half-written pages there)."""
import argparse, glob, json, os, queue, shutil, subprocess, sys, threading, time
import cv2, numpy as np

ROOT = os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')
MJ = os.environ.get('MANGAJANAI', 'D:/biblioteca/_ai/mangajanai')
MODELS = {'detail': '4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors',
          'denoise': '4x_IllustrationJaNai_V3denoise_FDAT_M_47k_fp16.safetensors'}
MODELS2 = {'detail': '2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors',  # --scale 2 (big raws, fumando)
           'denoise': '2x_IllustrationJaNai_V3denoise_FDAT_M_unshuffle_30k_fp16.safetensors'}
OV = 48  # spread halves overlap (px, source scale); the seam is cut in the middle of it
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
wr = lambda p, im, *a: cv2.imencode(os.path.splitext(p)[1], im, *a)[1].tofile(p)


def settings(inp, outdir, model, scale, device):
    # the GUI's default state with the folder workflow pointed at inp/outdir (PNG out); every colour chain uses `model`
    d = json.load(open(f'{MJ}/app/current/appstate2.json', encoding='utf-8'))
    d.update(SelectedDeviceIndex=device, UseCpu=device == 0, UseFp16=True, ModelsDirectory=f'{MJ}/backend/models',
             SelectedWorkflowIndex=0)
    w = d['Workflows']['$values'][0]
    w.update(SelectedTabIndex=1, InputFolderPath=inp, OutputFolderPath=outdir, OutputFilename='%filename%',
             OverwriteExistingFiles=True, UpscaleImages=True, UpscaleArchives=False, WebpSelected=False,
             PngSelected=True, AvifSelected=False, JpegSelected=False, UseLosslessCompression=True,
             ModeScaleSelected=True, ModeWidthSelected=False, ModeHeightSelected=False,
             ModeFitToDisplaySelected=False, UpscaleScaleFactor=scale,
             GrayscaleDetectionThreshold=w.get('GrayscaleDetectionThreshold', 12))
    for c in w['Chains']['$values']:
        if c['IsColor']:
            c['ModelFilePath'] = model
    return d


def stage_parts(im):
    # name suffix -> source crop; a spread = left/right halves with OV px overlap each side of the middle
    h, w = im.shape[:2]
    if w <= h:
        return {'': im}
    m = w // 2
    return {'__L': im[:, :m + OV], '__R': im[:, m - OV:]}


def stitch(parts, w, s):
    if '' in parts:
        return parts['']
    m = w // 2
    return np.hstack([parts['__L'][:, :m * s], parts['__R'][:, OV * s:]])


def backend(cfg, logf, timeout, idle=180):
    # a crashed worker process can leave the backend waiting forever: kill it after `idle` s without output
    t0, log, q = time.time(), [], queue.Queue()
    pr = subprocess.Popen([f'{MJ}/backend/python/python/python.exe', 'run_upscale.py', '--settings', cfg],
                          cwd=f'{MJ}/app/current/backend/src', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace')
    threading.Thread(target=lambda: [q.put(l) for l in pr.stdout] + [q.put(None)], daemon=True).start()
    with open(logf, 'w', encoding='utf-8') as lf:
        while True:
            try:
                line = q.get(timeout=idle)
            except queue.Empty:
                print(f'  no backend output for {idle}s: killed'); break
            if line is None: break
            lf.write(line); log.append(line.rstrip())
            if time.time() - t0 > timeout:
                print(f'  timeout {timeout}s: killed'); break
    pr.kill(); pr.wait()
    return log


def run(ch, pages, model, scale, device, timeout, tries=2):
    # one backend run per image (or spread half): with several images in flight its worker pipeline runs out of RAM
    stage = f'{MJ}/work/stage/{ch.replace("/", "_")}'
    inp, tmp, logf = f'{stage}/in', f'{stage}/out', f'{stage}/backend.log'
    cfg = f'{stage}/settings.json'
    os.makedirs(stage, exist_ok=True)
    json.dump(settings(inp, tmp, model, scale, device), open(cfg, 'w', encoding='utf-8'), indent=1)
    out_dir = f'{ROOT}/cleans_upscaled/{ch}'; os.makedirs(out_dir, exist_ok=True)
    bad, t0 = [], time.time()
    for p in pages:
        im = rd(f'{ROOT}/cleans/{ch}/{p}.webp'); h, w = im.shape[:2]; parts, t1 = {}, time.time()
        for suf, part in stage_parts(im).items():
            for d in (inp, tmp):
                shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
            wr(f'{inp}/{p}{suf}.png', part)
            f, r = f'{tmp}/{p}{suf}.png', None
            for _ in range(tries):  # transient CUDA errors (GPU shared with LaMa / another job): run again
                log = backend(cfg, logf, timeout)
                r = rd(f) if os.path.exists(f) else None
                if r is not None: break
            if r is None or r.shape[:2] != (part.shape[0] * scale, part.shape[1] * scale):
                break
            parts[suf] = r
        else:
            res = stitch(parts, w, scale)
            if res.shape[:2] == (h * scale, w * scale):
                wr(f'{out_dir}/{p}.webp', res, [cv2.IMWRITE_WEBP_QUALITY, 90])
                print(f'  {p}: {w}x{h} -> {w * scale}x{h * scale}  {time.time() - t1:.0f}s', flush=True)
                continue
        bad.append(p)
        print(f'  {p}: FAILED (backend log: {logf})\n    ' + '\n    '.join(log[-12:]), flush=True)
    print(f'{ch}: {len(pages) - len(bad)}/{len(pages)} pages -> {out_dir} ({time.time() - t0:.0f}s)')
    if bad:
        sys.exit(f'failed: {" ".join(bad)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ch'); ap.add_argument('pages', nargs='*')
    ap.add_argument('--model', default='detail'); ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--device', type=int, default=1); ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    pages = a.pages or sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(f'{ROOT}/cleans/{a.ch}/*.webp'))
    if not a.pages and not a.force:  # only new or re-cleaned pages
        up = lambda p: f'{ROOT}/cleans_upscaled/{a.ch}/{p}.webp'
        pages = [p for p in pages if not os.path.exists(up(p)) or
                 os.path.getmtime(up(p)) < os.path.getmtime(f'{ROOT}/cleans/{a.ch}/{p}.webp')]
    if not pages:
        sys.exit(f'{a.ch}: nothing to upscale')
    print(f'{a.ch}: {len(pages)} pages, {a.model} {a.scale}x', flush=True)
    run(a.ch, pages, (MODELS2 if a.scale == 2 else MODELS).get(a.model, a.model), a.scale, a.device, a.timeout)
