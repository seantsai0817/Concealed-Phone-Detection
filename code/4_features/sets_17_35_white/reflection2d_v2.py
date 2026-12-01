'''
Reflection-pattern-only phone finder with the 2D (azimuth x elevation) concealed pattern, all Nov 10 + Nov 11 sets (1-16).
  gain map G(d_el, d_az) = [phone under cloth] - [cloth only]  (Nov 5 board, phone_pattern_full_*.npz), folded to one quadrant
     (|d_az|,|d_el|), smoothed 0.5 deg. Measured box |d_az|<=7.75, |d_el|<=9.75 deg.
  per window (2 cm spots, 3 shapes, >=6 points): x = window median dB (or power-mean), d_az/d_el = mean of the points' 2D offsets
     (point_offsets_2d.py), b/s = median/std of this scan's windows at a similar total incidence angle (+-3 deg)
  LLR(o) = g(o) * (x - b - g(o)/2) / s^2 ; averaged (log-mean-exp) over a 2D Gaussian on the true offset, sd per axis = sqrt(sig^2 + window spread^2)
  variants: 2d_flat = CONTROL: same measured box, constant gain (map mean) inside -> tests whether the cross SHAPE matters
  variants: none (x-b only, no pattern) | 1D radial (previous) | 2D cross, zero gain outside the box | 2D, edge clamp outside |
            2D + unknown phone orientation (portrait map and 90-deg-rotated map averaged)
  spot = best shape; head/neck + lower legs skipped (body_regions.py); location = top spot (hit = within 8 cm of the phone centre);
  presence = scan maximum (concealed vs no-phone AUC; concealed > its own no-phone)
'''
import sys, json, numpy as np
from scipy.special import logsumexp
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.ndimage import gaussian_filter
sys.path.insert(0,'.'); from body_regions import regions
# v2 (2026-11-15): SYSTEM PATTERN = reflection_pattern_system (phones under light grey on the board  vs  light grey hung alone, at the RGB-D distance)
#   replaces phone_reflection_pattern2_result/phone_pattern_full_{phone,cloth}.npz (board behind the cloth). Measured box |d_az|<=9.0, |d_el|<=10.5 deg.
U='../reflection_pattern_system_white'; PF=f'{U}/pattern_phone_white.npz'; CF=f'{U}/pattern_cloth_white.npz'; KEY='full'
# ---------- gain maps
ga=np.arange(0,11.51,0.25); ge=np.arange(0,9.76,0.25)   # held-out white: measured box of the white phone pattern
def quad(f):
    d=np.load(f); f=RGI((d['del_deg'],d['daz_deg']),d[KEY],bounds_error=False,fill_value=np.nan)
    Q=[f(np.stack(np.meshgrid(sy*ge,sx*ga,indexing='ij'),-1)) for sx in (1,-1) for sy in (1,-1)]
    return np.nanmean(Q,0)
G2=quad(PF)-quad(CF); G2=gaussian_filter(G2,2)
TH=np.arange(0,13.01,0.5)
def radial(f):
    d=np.load(f); M=d[KEY]; R=np.hypot(*np.meshgrid(d['daz_deg'],d['del_deg'])); return np.array([np.nanmedian(M[np.abs(R-t)<0.5]) for t in TH])
G1=radial(PF)-radial(CF)
g2i=RGI((ge,ga),G2,bounds_error=False,fill_value=None)
def g2(dele,daz,mode):
    e=np.abs(dele); a=np.abs(daz); P=np.stack([np.clip(e,0,ge[-1]),np.clip(a,0,ga[-1])],-1); v=g2i(P)
    if mode=='flat': v=np.full(np.shape(v),float(G2.mean()))     # control: same box, no shape (mean gain everywhere inside)
    return v if mode=='edge' else np.where((e<=ge[-1])&(a<=ga[-1]),v,0.0)
def g1(t): t=np.abs(t); return np.where(t<=13,np.interp(t,TH,G1),0.0)
# ---------- windows
SH=[(0.04,0.08),(0.08,0.04),(0.05,0.05)]
def windows(s):
    d=np.load(f'data5_2d/{s}.npz'); xy=d['xy']; db=d['db']; lab=d['label']==1
    gx=np.arange(xy[:,0].min(),xy[:,0].max()+1e-9,0.02); gy=np.arange(xy[:,1].min(),xy[:,1].max()+1e-9,0.02)
    C=np.stack(np.meshgrid(gx,gy),-1).reshape(-1,2)
    dx=np.abs(xy[None,:,0]-C[:,None,0]); dy=np.abs(xy[None,:,1]-C[:,None,1])
    C=C[((dx<0.03)&(dy<0.03)).sum(1)>=3]; dx=np.abs(xy[None,:,0]-C[:,None,0]); dy=np.abs(xy[None,:,1]-C[:,None,1])
    out={k:np.full((len(C),3),np.nan) for k in ('med','pm','inc','daz','del','saz','sel')}
    for k,(hw,hh) in enumerate(SH):
        W=(dx<hw)&(dy<hh); ok=W.sum(1)>=6
        for i in np.where(ok)[0]:
            m=W[i]; out['med'][i,k]=np.median(db[m]); out['pm'][i,k]=10*np.log10(np.mean(10**(db[m]/10)))
            out['inc'][i,k]=d['inc'][m].mean(); a=np.abs(d['daz'][m]); e=np.abs(d['dele'][m])
            out['daz'][i,k]=a.mean(); out['del'][i,k]=e.mean(); out['saz'][i,k]=a.std(); out['sel'][i,k]=e.std()
    pc=xy[lab].mean(0) if lab.sum()>=5 else None
    out['dist']=np.linalg.norm(C-pc,axis=1)*100 if pc is not None else np.full(len(C),np.inf)
    R,_=regions(xy,C); out.update(C=C,ph=pc is not None,skip=R['head_neck']|R['lower_legs'],pc=pc)
    return out
def background(x,th):
    B=np.full(x.shape,np.nan); S=np.full(x.shape,np.nan)
    for k in range(x.shape[1]):
        g=np.isfinite(x[:,k])
        for i in np.where(g)[0]:
            nb=g&(np.abs(th[:,k]-th[i,k])<3)
            if nb.sum()<20: nb=g
            B[i,k]=np.median(x[nb,k]); S[i,k]=max(np.std(x[nb,k]),0.5)
    return B,S
GR=np.arange(-15,15.01,1.0); GA,GE=np.meshgrid(GR,GR,indexing='ij'); GA=GA.ravel(); GE=GE.ravel()
def score(W,stat,var,sig=5.0):
    x=W[stat]
    if 'B_'+stat not in W: W['B_'+stat],W['S_'+stat]=background(x,W['inc'])
    B,S=W['B_'+stat],W['S_'+stat]; z=x-B
    if var=='none': sc=z/S
    elif var=='1d':
        grid=np.arange(-30,30.01,1.0); g=g1(W['inc'][...,None]+grid); sd=np.sqrt(sig**2+np.nan_to_num(W['saz'])**2)
        L=g*(z[...,None]-g/2)/S[...,None]**2; lp=-0.5*(grid/sd[...,None])**2; lp-=logsumexp(lp,-1,keepdims=True); sc=logsumexp(L+lp,-1)
    else:
        a=W['daz'][...,None]+GA; e=W['del'][...,None]+GE
        maps=[g2(e,a,{'2d_edge':'edge','2d_flat':'flat'}.get(var,'zero'))]
        if var=='2d_orient': maps.append(g2(a,e,'zero'))          # phone rotated 90 deg: swap the two axes
        sa=np.sqrt(sig**2+np.nan_to_num(W['saz'])**2); se=np.sqrt(sig**2+np.nan_to_num(W['sel'])**2)
        lp=-0.5*((GA/sa[...,None])**2+(GE/se[...,None])**2); lp-=logsumexp(lp,-1,keepdims=True)
        sc=logsumexp([logsumexp(g*(z[...,None]-g/2)/S[...,None]**2+lp,-1) for g in maps],0)-np.log(len(maps))
    sc=np.where(np.isfinite(x),sc,np.nan)
    k=np.nanargmax(np.nan_to_num(sc,nan=-1e9),1); spot=sc[np.arange(len(sc)),k]; spot[W['skip']]=np.nan
    return spot
def rank_top(C,sc):
    o=np.argsort(-np.nan_to_num(sc,nan=-1e9)); t=[]
    for i in o:
        if all(np.linalg.norm(C[i]-C[j])>0.10 for j in t): t.append(i)
        if len(t)==3: break
    return t
auc=lambda p,n:np.mean([(a>b)+0.5*(a==b) for a in p for b in n])
if __name__=='__main__':
    K=list(range(1,17)); Cs=[f'2.5m_c{k:02d}' for k in K]; Ns=[f'2.5m_n{k:02d}' for k in K]
    import os
    if os.path.exists('data5_2d/_windows.npy'): W=np.load('data5_2d/_windows.npy',allow_pickle=True).item()
    else: W={s:windows(s) for s in Cs+Ns}; np.save('data5_2d/_windows.npy',W,allow_pickle=True)
    for s in Cs+Ns:
        for st in ('med','pm'):
            if 'B_'+st not in W[s]: W[s]['B_'+st],W[s]['S_'+st]=background(W[s][st],W[s]['inc'])
    np.save('data5_2d/_windows.npy',W,allow_pickle=True); print('backgrounds ready',flush=True)
    print('2D gain map (dB), rows |d_el| 0,2,4,6,8,9.75 ; cols |d_az| 0,2,4,6,7.75')
    for e in (0,2,4,6,8,9.75): print(f'  el {e:4.1f}: '+' '.join(f'{float(g2(np.array([e]),np.array([a]),"zero")[0]):+5.1f}' for a in (0,2,4,6,7.75)))
    print('phone windows (best spot within 4 cm): mean |d_az| / |d_el| / inc (deg) and whether inside the measured box:')
    for s in Cs:
        w=W[s]; i=np.where(w['dist']<=4)[0]; a=np.nanmean(w['daz'][i]); e=np.nanmean(w['del'][i]); t=np.nanmean(w['inc'][i])
        print(f'  {s}: d_az {a:5.1f}  d_el {e:5.1f}  inc {t:5.1f}  inside box: {"yes" if a<=7.75 and e<=9.75 else "no"}')
    res={}
    for stat in ('med','pm'):
        CF=[('none',0),('1d',5),('2d_zero',5),('2d_zero',3),('2d_zero',8),('2d_edge',5),('2d_orient',5),('2d_flat',5),('2d_flat',3)]
        if len(sys.argv)>1: CF=[CF[int(i)] for i in sys.argv[1].split(',')]
        if len(sys.argv)>2 and stat not in sys.argv[2].split(','): continue
        for var,sig in CF:
            out={}
            for s in Cs+Ns:
                sp=score(W[s],stat,var,sig); t=rank_top(W[s]['C'],sp); d=W[s]['dist']
                near=d<=4; r=int(np.sum(np.nan_to_num(sp,nan=-1e9)>np.nanmax(sp[near]))) if W[s]['ph'] else None
                out[s]=dict(mx=np.nanmax(sp),h1=bool(d[t[0]]<=8),h3=bool(any(d[i]<=8 for i in t)),rank=r)
            res[(stat,var,sig)]=out
            for nm,ks in (('all 16',K),('Nov10 1-10',K[:10]),('Nov11 11-16',K[10:])):
                c=[f'2.5m_c{k:02d}' for k in ks]; n=[f'2.5m_n{k:02d}' for k in ks]
                lab=f'{ {"med":"median","pm":"power-mean"}[stat]:10s} {var:9s}'+(f' sd{sig}' if sig else '    ')
                print(flush=True) if False else None
                print(f'{lab:26s} {nm:12s} top1 {sum(out[s]["h1"] for s in c):2d}/{len(c)} top3 {sum(out[s]["h3"] for s in c):2d}/{len(c)} | '
                      f'AUC {auc([out[s]["mx"] for s in c],[out[s]["mx"] for s in n]):.2f} | c>own n {sum(out[a]["mx"]>out[b]["mx"] for a,b in zip(c,n))}/{len(c)}')
            print(f'{"":26s} phone rank per set (0 = top spot): '+' '.join(str(out[s]['rank']) for s in Cs),flush=True)
    pass #np.save('data5_2d/_results.npy',{str(k):v for k,v in res.items()},allow_pickle=True)
