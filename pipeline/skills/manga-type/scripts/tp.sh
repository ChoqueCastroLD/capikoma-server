#!/bin/bash
# tp.sh <page> [--preview]: typeset one page (PSD + PNG via Capishot), print size/lines per item,
# then _work/view.jpg = raw | result at raw size. env: CH (default vol1/c001), LANG_T (default es), MANGA_ROOT
cd /d/mangas; PY=/d/mangas/_ai/venv/Scripts/python.exe; pg=$1; shift
CH=${CH:-vol1/c001}; LT=${LANG_T:-es}; R=${MANGA_ROOT:-D:/biblioteca/sbr2}
rm -f "$R/_work/view.jpg"
timeout 600 $PY .claude/skills/manga-type/scripts/typeset.py $LT $CH $pg "$@" 2>&1 | iconv -f latin1 -t utf-8 | grep -v '^$'
$PY - "$pg" "$CH" "$LT" "$R" "$@" <<'PE'
import cv2,numpy as np,sys,os
pg,ch,lt,R=sys.argv[1:5]; prev='--preview' in sys.argv
p=f'{R}/_work/prev_{pg}.png' if prev else f'{R}/type_{lt}/{ch}/{pg}.png'
if not os.path.exists(p): sys.exit()
r=cv2.imdecode(np.fromfile(f'{R}/raw/{ch}/{pg}.jpg',np.uint8),1)
a=cv2.resize(cv2.imdecode(np.fromfile(p,np.uint8),1),(r.shape[1],r.shape[0]),interpolation=cv2.INTER_AREA)
cv2.imwrite(f'{R}/_work/view.jpg',np.vstack([r,a]) if r.shape[1]>r.shape[0] else np.hstack([r,a]))
PE
