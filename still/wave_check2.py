import numpy as np
from still_wave import *
def water(x=None,y=None,kind="fish"):
    c=torch.full((1,H,W),CW,device=dev); r=torch.full((1,H,W),1000.,device=dev)
    if x is not None: e=((xx-x)/9)**2+((yy-y)/3.5)**2; m=torch.sigmoid((1-e)*4)[None]; r=r*(1-m)+150*m; c=c*(1-m)+1000*m
    return c,r
g=lambda: np.random.default_rng(1)
print('cal',calibrate()); z0,dt=shoot(g(),*water(),0.)
for x,y in ((300.,199.),(449.,199.),(449.,130.)):
    z,_=shoot(g(),*water(x,y),0.); I=(np.abs(image(z-z0,dt))**2).mean(0); r,a=np.unravel_index(I.argmax(),I.shape); R=math.hypot(x-SX,y-SY-ROW.mean())
    k=np.abs((z-z0)[0,M//2]).argmax(); print("truth",(x,y),"range",round(R),"| image range",RG[r],"depth",round(SY+ROW.mean()+RG[r]*math.sin(ANG[a])),"| raw arrival says range",round(k*dt*CW/2/DX))
