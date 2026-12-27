"""Along-track array factors at a fixed elevation through the face normal.
Energies referenced to the uncut transmitter and six row receiver in a plane wave.
Length-weighted spatially white receiver noise. No range spreading here.
"""
from pathlib import Path
import numpy as np, csv
out=Path(__file__).resolve().parent
L=.15; gap=.00025; c=1480.; freq=np.linspace(420e3,480e3,9)
grid=np.arange(-400,401)/40
def elements(n):
    w=(L-(n-1)*gap)/n
    return (np.arange(n)-(n-1)/2)*(w+gap),w
def manifold(n,r,a,el=0.):
    # Paraxial geometry along the strip, exact centre-to-point range at each quadrature node.
    x,w=elements(n)
    m=int(np.ceil(120/n))
    line=(x[:,None]+w*((np.arange(m)+.5)/m-.5)).reshape(-1)
    dr=np.sqrt(r*r+line**2-2*r*np.sin(np.radians(a[:,None]))*line)-r
    return np.stack([np.exp(-2j*np.pi*f/c*dr).reshape(len(a),n,m).mean(-1) for f in freq],1)*np.sqrt(w/L)
def beam(mat,idx):
    # Equal power per segment, true time delays electronically focus to the cell.
    v=mat[idx]
    weights=np.conj(v)/np.maximum(abs(v),1e-12)/np.sqrt(v.shape[-1])
    return np.einsum('afn,fn->af',mat,weights)
def first_limit(ok):
    return round(np.arange(len(ok))[np.argmin(ok)]*.025-.025,4) if not np.all(ok) else (len(ok)-1)*.025
def scan(r):
    results=[]
    for n in [1,2,3,4,6,8,12,16]:
        v=manifold(n,r,grid)
        tx0=manifold(1,r,grid)[:,:,0]
        maxid=int(min(9,n*.75+1)*40)
        for mode in ['fixed','steered']:
            curves=[]
            for i in range(400,401+maxid):
                rx=beam(v,i)
                tx=tx0 if mode=='fixed' else rx
                # Envelope energy at known range, integrated across chirp band.
                p=np.mean(abs(rx*tx)**2,axis=1)
                peak=np.argmax(p)
                far=p[np.abs(grid-grid[peak])>1.25].max()
                curves.append([10*np.log10(p[i]),abs(grid[peak]-grid[i]),10*np.log10(far/p[peak])])
            gain,bias,ghost=np.array(curves).T
            ok=(gain>=-6)&(bias<=.35+1e-8)&(ghost<=-6)
            results.append([r,n,mode,first_limit(gain>=-6),max(0,first_limit(ok)),gain[40],bias[40],ghost[40]])
    return results
if __name__=='__main__':
    with open(out/'steering.csv','w') as f:
        w=csv.writer(f);w.writerow('m sections tx gain_limit_deg clean_limit_deg gain_at_1dB peak_error_at_1deg ghost_at_1dB'.split())
        for r in (5,10,15,20,30.48):
            w.writerows(scan(r)); f.flush()
