# compare coloured lettering raw vs final per item, inside the bubble only: centre, long/short side, angle.
# "dark" = black lettering (sum RGB < 300) instead of the colour mask
# redfit.py pg [items] [t=r,dg,db]   (mask: R>r, R-G>dg, R-B>db)   [c=r,g,b,tol] = pixels within tol of that colour (purple etc.)
import os; os.chdir(os.environ.get('MANGA_ROOT', 'D:/biblioteca/sbr2')); CH = os.environ.get('CH', 'vol1/c001'); LANG = os.environ.get('LANG_T', 'es')  # run from anywhere
import cv2,numpy as np,json,sys
a=sys.argv[1:]; pg=a[0]; dark="dark" in a; a=[x for x in a if x!="dark"]; t=[x for x in a if x.startswith("t=")]; cc=[x for x in a if x.startswith("c=")]; C=tuple(map(int,cc[0][2:].split(','))) if cc else None
T=tuple(map(int,t[0][2:].split(','))) if t else (110,50,40); sel=[int(x) for x in a[1:] if not x[:2] in ('t=','c=')]
raw=cv2.imdecode(np.fromfile(f'raw/{CH}/{pg}.jpg',np.uint8),1); H,W=raw.shape[:2]
cl=cv2.imdecode(np.fromfile(f'cleans_upscaled/{CH}/{pg}.webp',np.uint8),1)
imgs={'raw':cv2.resize(raw,(W*4,H*4),interpolation=cv2.INTER_CUBIC),'our':cv2.imdecode(np.fromfile(f'type_{LANG}/{CH}/{pg}.png',np.uint8),1)}
j=json.load(open(f'type_{LANG}/{CH}/{pg}.json',encoding='utf-8'))
for i,it in enumerate(j['items']):
    if sel and i not in sel: continue
    x0,y0,x1,y1=it['box']; m=np.zeros((H*4+2,W*4+2),np.uint8)
    cv2.floodFill(cl.copy(),m,((x0+x1)*2,(y0+y1)*2),0,(12,)*3,(12,)*3,cv2.FLOODFILL_MASK_ONLY|(255<<8)|4)
    bub=cv2.morphologyEx((m[1:-1,1:-1]>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    bub=cv2.erode(bub,np.ones((9,9),np.uint8)); row=[]
    for n,img in imgs.items():
        b,g,r=[img[...,k].astype(int) for k in range(3)]
        ink=(np.sqrt((r-C[0])**2+(g-C[1])**2+(b-C[2])**2)<C[3]) if C else ((r+g+b)<300) if dark else ((r>T[0])&(r-g>T[1])&(r-b>T[2]))
        ys,xs=np.nonzero(ink&(bub>0))
        if not len(xs): row.append(f'{n}: none'); continue
        (rx,ry),(rw,rh),ra=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32))
        if rh>rw: rw,rh,ra=rh,rw,ra+90
        if ra>45: ra-=180
        row.append(f'{n}: c=({rx/4:.1f},{ry/4:.1f}) long={rw/4:.1f} short={rh/4:.1f} ang={ra:.1f}')
    print(i,' | '.join(row))
