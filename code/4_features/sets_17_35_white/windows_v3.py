'''
v3 search windows (Sean 11/15: try tilted and bigger windows). Every window = rectangle centred on a 2 cm spot, half-width hw, half-height hh (m),
rotated by ang degrees in the image plane. Same per-window statistics as reflection2d_v2.windows (median, power-mean, camera angles).
SETS: base3 = the 3 windows used so far; tilt = + phone-size windows tilted +-30, +-60 deg; big = + 12x20 / 20x12 cm; all = base3 + tilt + big
  out: data5_2d/_windows_v3.npy  (shape axis follows SHAPES below)
'''
import sys, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,'results_unseen_test')
from body_regions import regions
import reflection2d_v2 as R
SHAPES=[(0.04,0.08,0),(0.08,0.04,0),(0.05,0.05,0),            # base3: 8x16, 16x8, 10x10 cm
        (0.04,0.08,30),(0.04,0.08,-30),(0.04,0.08,60),(0.04,0.08,-60),   # tilted phone-size windows
        (0.06,0.10,0),(0.10,0.06,0)]                           # bigger: 12x20, 20x12 cm
SETS={'base3':[0,1,2],'tilt':[0,1,2,3,4,5,6],'big':[0,1,2,7,8],'all':list(range(9))}
def inside(dx,dy,hw,hh,ang,grow=0.0):
    c,s=np.cos(np.radians(ang)),np.sin(np.radians(ang)); u=np.abs(dx*c+dy*s); v=np.abs(-dx*s+dy*c); return (u<hw+grow)&(v<hh+grow)
def windows(s):
    d=np.load(f'data5_2d/{s}.npz'); xy=d['xy']; db=d['db']; lab=d['label']==1
    gx=np.arange(xy[:,0].min(),xy[:,0].max()+1e-9,0.02); gy=np.arange(xy[:,1].min(),xy[:,1].max()+1e-9,0.02)
    C=np.stack(np.meshgrid(gx,gy),-1).reshape(-1,2)
    dx=xy[None,:,0]-C[:,None,0]; dy=xy[None,:,1]-C[:,None,1]
    C=C[((np.abs(dx)<0.03)&(np.abs(dy)<0.03)).sum(1)>=3]; dx=xy[None,:,0]-C[:,None,0]; dy=xy[None,:,1]-C[:,None,1]
    nS=len(SHAPES); out={k:np.full((len(C),nS),np.nan) for k in ('med','pm','inc','daz','del','saz','sel')}
    for k,(hw,hh,ang) in enumerate(SHAPES):
        W=inside(dx,dy,hw,hh,ang); ok=W.sum(1)>=6
        for i in np.where(ok)[0]:
            m=W[i]; out['med'][i,k]=np.median(db[m]); out['pm'][i,k]=10*np.log10(np.mean(10**(db[m]/10)))
            out['inc'][i,k]=d['inc'][m].mean(); a=np.abs(d['daz'][m]); e=np.abs(d['dele'][m])
            out['daz'][i,k]=a.mean(); out['del'][i,k]=e.mean(); out['saz'][i,k]=a.std(); out['sel'][i,k]=e.std()
    pc=xy[lab].mean(0) if lab.sum()>=5 else None
    out['dist']=np.linalg.norm(C-pc,axis=1)*100 if pc is not None else np.full(len(C),np.inf)
    Rg,_=regions(xy,C); out.update(C=C,ph=pc is not None,skip=Rg['head_neck']|Rg['lower_legs'],pc=pc)
    for st in ('med','pm'): out['B_'+st],out['S_'+st]=R.background(out[st],out['inc'])
    return out
if __name__=='__main__':
    W={}
    for s in sys.argv[1:]:   # held-out copy: scene list from the command line (functions unchanged)
        W[s]=windows(s); print(s,len(W[s]['C']),'spots',flush=True)
    np.save('data5_2d/_windows_v3.npy',W,allow_pickle=True)
