# text cut by the page edge: pixels where our PNG differs from the clean within E px of the page border
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2,numpy as np,glob,os,sys
E=int(sys.argv[1]) if len(sys.argv)>1 else 6
for p in sorted(glob.glob(f'type_{LANG}/{CH}/p*.png')):
    pg=os.path.basename(p)[:-4]; c=f'cleans_upscaled/{CH}/{pg}.webp'
    if not os.path.exists(c): continue
    o=cv2.imdecode(np.fromfile(p,np.uint8),1); k=cv2.imdecode(np.fromfile(c,np.uint8),1)
    if o.shape!=k.shape: print(pg,'size mismatch'); continue
    d=(np.abs(o.astype(int)-k).max(2)>60)
    hits={n:int(m.sum()) for n,m in (('L',d[:,:E]),('R',d[:,-E:]),('T',d[:E]),('B',d[-E:]))}
    hits={n:v for n,v in hits.items() if v>20}
    if hits: print(pg,hits)
