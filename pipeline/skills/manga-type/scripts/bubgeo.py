# bubble interior geometry from the clean (flood fill at the item centre): bubgeo.py pg items...
# prints centroid, inner width/height along the bubble axis, axis tilt (rotate convention: + = top leans right)
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2,numpy as np,json,sys,math
pg=sys.argv[1]; sel=[int(x) for x in sys.argv[2:]]
cl=cv2.imdecode(np.fromfile(f'cleans_upscaled/{CH}/{pg}.webp',np.uint8),1); H,W=cl.shape[:2]
j=json.load(open(f'type_{LANG}/{CH}/{pg}.json',encoding='utf-8'))
for i in sel:
    it=j['items'][i]; x0,y0,x1,y1=it['box']; m=np.zeros((H+2,W+2),np.uint8)
    seed=(int(it.get('cx',(x0+x1)/2)*4),int(it.get('cy',(y0+y1)/2)*4))
    cv2.floodFill(cl.copy(),m,seed,0,(14,)*3,(14,)*3,cv2.FLOODFILL_MASK_ONLY|(255<<8)|4)
    a=cv2.morphologyEx((m[1:-1,1:-1]>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((31,31),np.uint8))
    ys,xs=np.nonzero(a); pts=np.stack([xs,ys],1).astype(np.float32)
    (rx,ry),(rw,rh),ra=cv2.minAreaRect(pts)
    if rh<rw: rw,rh,ra=rh,rw,ra-90
    if ra<-45: ra+=180
    if ra>45: ra-=90
    print(i,f'centroid=({xs.mean()/4:.1f},{ys.mean()/4:.1f}) inner w={rw/4:.1f} h={rh/4:.1f} tilt={ra:.1f}  text cx,cy={it.get("cx")},{it.get("cy")} size={it.get("size")} rot={it.get("rotate")}')
