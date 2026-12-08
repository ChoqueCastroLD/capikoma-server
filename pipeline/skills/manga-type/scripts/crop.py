# crop.py pg x0 y0 x1 y1 [out]  -> raw(4x) | ours side by side, raw px coords
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2,numpy as np,sys
pg=sys.argv[1]; x0,y0,x1,y1=[int(v)*4 for v in sys.argv[2:6]]; out=sys.argv[6] if len(sys.argv)>6 else '_work/view.jpg'
raw=cv2.imdecode(np.fromfile(f'raw/{CH}/{pg}.jpg',np.uint8),1);H,W=raw.shape[:2]
our=cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png',np.uint8),1)
r=cv2.resize(raw,(W*4,H*4),interpolation=cv2.INTER_CUBIC)
v=np.hstack([r[y0:y1,x0:x1],our[y0:y1,x0:x1]])
if v.shape[1]>1900: v=cv2.resize(v,None,fx=1900/v.shape[1],fy=1900/v.shape[1],interpolation=cv2.INTER_AREA)
cv2.imwrite(out,v)
