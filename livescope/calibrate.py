"""Reads each real pane frame's scale: grid spacing, then the transducer's spot and fan edges from the two white lines. Writes cal.json, then cal2.json, beside the pane folder.
Pane frames: ffmpeg -i clip -vf "fps=1/2,crop=1256:326:24:24" pane/p%03d.png, clip cut from 0:25 to 7:40 at 1080p. Keep them out of the repo. Usage: python -I calibrate.py <folder holding pane/>"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from measure import lines
from multiprocessing import Pool
B = sys.argv[1].rstrip('/') + '/' if len(sys.argv) > 1 else './'


def grid(f):
    I=np.asarray(Image.open(f).convert('RGB')); 
    if I[:,:,2].mean()>60 or I[150:,200:,0].mean()<5: return f,None
    sx,ox,px=lines(I[20:300],0,40,160); sy,oy,py=lines(I[:,220:],1,30,130)
    return f[-8:-4],[round(float(v),2) for v in (sx,ox,px,sy,oy,py)]

def spot(a):
    f,c=a
    if c is None: return f,None
    I=np.asarray(Image.open(B+f'pane/{f}.png').convert('RGB')).astype(float); W=np.clip(I.min(-1)-60,0,150)/150; H,WW=W.shape
    _,ox,px,_,oy,py=c; pyf=py/5; best=(-1,)
    for u in (2,5,10):
        ppf=px/u
        for k in range(0,4):
            x0=ox+k*px
            if x0>WW*.35: continue
            for dep in np.arange(.5,1.8,.1):
                y0=oy+dep*pyf
                for up in np.arange(2,11,.5):
                    s=np.linspace(.5,dep/np.tan(np.radians(up))*.95,40); xr=x0+s*ppf; yr=y0-s*np.tan(np.radians(up))*pyf
                    dn=180-135+up; t=np.linspace(2.,x0/ppf*.97 if x0>2*ppf else 2.1,60); xl=x0-t*ppf; yl=y0+t*np.tan(np.radians(dn))*pyf
                    def g(x,y):
                        i=np.rint(y).astype(int); j=np.rint(x).astype(int); ok=(i>=0)&(i<H)&(j>=0)&(j<WW); return W[i[ok],j[ok]].mean() if ok.sum()>5 else 0
                    q=g(xr,yr)+g(xl,yl)
                    if q>best[0]: best=(float(q),u,float(x0),float(ppf),float(y0),float(pyf),float(dep),float(up))
    return f,best

if __name__ == '__main__':
    with Pool(4) as p:
        R = [r for r in p.map(grid, sorted(glob.glob(B + 'pane/p*.png'))) if r[1]]; O = p.map(spot, R, chunksize=4)
    json.dump(R, open(B + 'cal.json', 'w')); json.dump(O, open(B + 'cal2.json', 'w')); print(len(O), 'frames')
