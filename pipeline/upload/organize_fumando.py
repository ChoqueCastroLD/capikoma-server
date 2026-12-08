# Extrae los .cbz (JXL) de fumando/download a fumando/raw/vol<N>/c<NNN>/p<PAGE>.png + manifest.json por tomo
import zipfile, glob, os, re, json, subprocess, shutil, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = sys.argv[1]
DL, RAW, TMP = os.path.join(ROOT, 'download'), os.path.join(ROOT, 'raw'), os.path.join(ROOT, '_work', 'extract')
def decode(job):
    src, dst = job
    if os.path.exists(dst): return dst, 'skip'
    r = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', src, dst + '.tmp.png'], capture_output=True, text=True)
    if r.returncode: return dst, 'ERROR ' + r.stderr.strip()[:200]
    os.replace(dst + '.tmp.png', dst); return dst, 'ok'
for cbz in sorted(glob.glob(os.path.join(DL, '*.cbz'))):
    vol = 'vol' + str(float(re.search(r' v(\d+(?:\.\d+)?)', os.path.basename(cbz)).group(1))).removesuffix('.0')
    tmp = os.path.join(TMP, vol); os.makedirs(tmp, exist_ok=True)
    z = zipfile.ZipFile(cbz); manifest = []; jobs = []; other = []
    for i, info in enumerate(z.infolist()):
        if info.is_dir(): continue
        name = os.path.basename(info.filename)
        if not name.lower().endswith('.jxl'): other.append(name); continue
        m = re.search(r' - c(\d+)(x\d+)? \(v[\d.]+\) - p(\d+(?:x\d+)?)', name)
        chap, part, page = int(m.group(1)), m.group(2) or '', m.group(3)
        tags = re.findall(r'\[([^\]]+)\]', name)
        out_dir = os.path.join(RAW, vol, f'c{chap:03d}'); os.makedirs(out_dir, exist_ok=True)
        src = os.path.join(tmp, f'{i:04d}.jxl')
        if not os.path.exists(src): open(src, 'wb').write(z.read(info))
        dst = os.path.join(out_dir, f'p{page}.png'); assert not any(j[1] == dst for j in jobs), dst
        jobs.append((src, dst))
        manifest.append({'file': f'c{chap:03d}/p{page}.png', 'chapter': chap, 'part': part, 'page': page, 'tags': sorted(set(tags)), 'source': name})
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(decode, jobs))
    errs = [r for r in res if not r[1] in ('ok', 'skip')]
    json.dump({'archive': os.path.basename(cbz), 'other_files': other, 'pages': manifest}, open(os.path.join(RAW, vol, 'manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    chaps = sorted({p['chapter'] for p in manifest})
    print(f'{vol}: {len(manifest)} páginas, caps {chaps[0]}-{chaps[-1]} ({len(chaps)}), otros archivos: {other}, errores: {len(errs)}', flush=True)
    for e in errs: print('   ', e, flush=True)
    shutil.rmtree(tmp)
