'''
Reflection pattern from beams.npz (per-beam values at the RGB-D distance), same fold / fill / smooth steps as phone_reflection_pattern2_result/mirror_pattern.py.
  1. offsets from the specular direction for every beam: specular = beam along the surface normal (RGB-D plane of the region, per capture)
       d_az = atan2(b_x,b_z) - atan2(-n_x,-n_z), d_el = -(atan2(b_y,b_z) - atan2(-n_y,-n_z))   (camera frame; + = right / up)
  2. CLOTH only: fold highlights replaced (Sean 11/14: the cloth itself scatters steadily, the red spots are folds):
       per capture: a beam more than FOLD_DB (8 dB) above the capture's median level is a fold highlight (the red spots);
       it is replaced by the median of the NON-flagged beams in its 7x7 beam neighbourhood (capture median if none).  (flag maps in <group>_folds.jpg)
       [first try, 7x7 local-median outlier test: missed the wide red stripes of the white T-shirt because the stripes fill the window]
  3. grid in offset space (beam-sized cells 0.33 x 0.49 deg), captures averaged where they overlap (dB)
  4. fold into |d_az|,|d_el|, unfold to 4 quadrants, fill gaps from neighbours, Gaussian smooth (sigma 1 cell) -- as mirror_pattern.py
  out: pattern_<group>.npz (full, full_raw, filled, quadrant, count, daz_deg, del_deg), pattern_<group>.jpg
  python3 build_pattern.py <group name> <cloth|phone> <result dir> <scan ...>
'''
import sys, numpy as np
from scipy.ndimage import gaussian_filter, generic_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
grp,kind,res=sys.argv[1:4]; scans=sys.argv[4:]; OUT='phone_reflection_pattern3_result'
SA,SE=0.33,0.49; FOLD_DB=8.0
B={}
for s in scans:
    d=np.load(f'{res}/{s}/beams.npz'); b=d['dirc']; n=d['n']
    daz=np.degrees(np.arctan2(b[:,0],b[:,2])-np.arctan2(-n[0],-n[2])); dele=-np.degrees(np.arctan2(b[:,1],b[:,2])-np.arctan2(-n[1],-n[2]))
    B[s]=dict(ia=d['ia'],ie=d['ie'],val=d['val'].astype(float),daz=daz,del_=dele,flag=np.zeros(len(daz),bool),raw=d['val'].astype(float))
# ---- 2. fold highlights (cloth)
if kind=='cloth':
    fig,ax=plt.subplots(2,len(scans),figsize=(4.2*len(scans),9),squeeze=False)
    for j,s in enumerate(scans):
        q=B[s]; a0,e0=q['ia'].min(),q['ie'].min(); G=np.full((q['ie'].max()-e0+1,q['ia'].max()-a0+1),np.nan); G[q['ie']-e0,q['ia']-a0]=q['val']
        med=np.median(q['val']); f=q['val']>med+FOLD_DB; Gn=G.copy(); Gn[q['ie'][f]-e0,q['ia'][f]-a0]=np.nan
        L=generic_filter(Gn,np.nanmedian,size=7,mode='constant',cval=np.nan); lm=L[q['ie']-e0,q['ia']-a0]; lm=np.where(np.isfinite(lm),lm,med)
        q['flag']=f; q['val']=np.where(f,lm,q['val'])
        print(f'{s:12s}: {f.sum()} of {len(f)} beams ({np.mean(f):.0%}) flagged as fold highlights (> {med+FOLD_DB:.1f} dB = capture median {med:.1f} + {FOLD_DB:.0f}); '
              f'they were {np.mean(q["raw"][f]-lm[f]) if f.any() else 0:.1f} dB above their surroundings; capture mean (power) before/after {10*np.log10(np.mean(10**(q["raw"]/10))):.1f}/{10*np.log10(np.mean(10**(q["val"]/10))):.1f} dB',flush=True)
        for k,(v,tt) in enumerate(((q['raw'],'measured'),(q['val'],'fold highlights replaced'))):
            A=ax[k,j]; sc=A.scatter(q['ia'],q['ie'],c=v,cmap='turbo',vmin=90,vmax=125,s=22,marker='s')
            if k==0: A.scatter(q['ia'][f],q['ie'][f],facecolors='none',edgecolors='k',s=40,lw=1.2,marker='s')
            A.set_title(f'{s}: {tt}',fontsize=10); A.set_aspect(SE/SA); A.invert_xaxis() if False else None; A.set_xticks([]); A.set_yticks([])
    fig.colorbar(sc,ax=ax,shrink=0.6,label='dB at the RGB-D distance'); fig.suptitle(f'{grp}: beams in the torso region (beam grid), black squares = flagged fold highlights',fontsize=13)
    plt.savefig(f'{OUT}/{grp}_folds.jpg',dpi=60,bbox_inches='tight')
# ---- 3. grid in offset space
allaz=np.concatenate([B[s]['daz'] for s in scans]); allel=np.concatenate([B[s]['del_'] for s in scans])
ra=np.ceil(np.abs(allaz).max()/SA)*SA; re=np.ceil(np.abs(allel).max()/SE)*SE
xa=np.arange(-ra,ra+1e-9,SA); ye=np.arange(-re,re+1e-9,SE)
per=[]
for s in scans:
    q=B[s]; S=np.zeros((len(ye),len(xa))); N=np.zeros_like(S); i=np.round((q['del_']+re)/SE).astype(int); j=np.round((q['daz']+ra)/SA).astype(int)
    np.add.at(S,(i,j),q['val']); np.add.at(N,(i,j),1); per.append(np.where(N>0,S/np.maximum(N,1),np.nan))
per=np.stack(per); cnt=np.isfinite(per).sum(0); comb=np.where(cnt>0,np.nansum(per,0)/np.maximum(cnt,1),np.nan)
for a in range(len(scans)):
    for b in range(a+1,len(scans)):
        m=np.isfinite(per[a])&np.isfinite(per[b])
        if m.sum()>10: print(f'  overlap {scans[a]} & {scans[b]}: {m.sum()} cells, mean difference {np.mean(per[a][m]-per[b][m]):+.1f} dB, corr {np.corrcoef(per[a][m],per[b][m])[0,1]:.2f}')
# ---- 4. fold / fill / smooth (mirror_pattern.py)
A,E=np.meshgrid(xa,ye); ok=np.isfinite(comb); na=int(round(ra/SA))+1; ne=int(round(re/SE))+1
Sq=np.zeros((ne,na)); Nq=np.zeros_like(Sq); ia=np.round(np.abs(A[ok])/SA).astype(int); ie=np.round(np.abs(E[ok])/SE).astype(int)
np.add.at(Sq,(ie,ia),comb[ok]); np.add.at(Nq,(ie,ia),1); Q=np.where(Nq>0,Sq/np.maximum(Nq,1),np.nan)
unfold=lambda Q:np.vstack([np.hstack([Q[:0:-1,:0:-1],Q[:0:-1,:]]),np.hstack([Q[:,:0:-1],Q])])
def fill(Q,sig=1.0):
    F=unfold(Q); ok=np.isfinite(F); num=gaussian_filter(np.where(ok,F,0),sig,mode='nearest'); den=gaussian_filter(ok.astype(float),sig,mode='nearest')
    out=np.where(ok,F,np.where(den>0.05,num/np.maximum(den,1e-9),np.nan))
    for _ in range(3):
        ok2=np.isfinite(out); num=gaussian_filter(np.where(ok2,out,0),sig*1.5,mode='nearest'); den=gaussian_filter(ok2.astype(float),sig*1.5,mode='nearest')
        out=np.where(ok2,out,np.where(den>0.05,num/np.maximum(den,1e-9),np.nan))
    return out
def smooth(F,sig=1.0):
    ok=np.isfinite(F); return np.where(ok,gaussian_filter(np.where(ok,F,0),sig,mode='nearest')/np.maximum(gaussian_filter(ok.astype(float),sig,mode='nearest'),1e-9),np.nan)
Fraw=unfold(Q); Ffill=fill(Q); Ff=smooth(Ffill)
xf=np.arange(-(na-1),na)*SA; yf=np.arange(-(ne-1),ne)*SE
print(f'{grp}: offsets covered |d_az| <= {ra:.1f}, |d_el| <= {re:.1f} deg; quadrant cells measured {np.isfinite(Q).sum()} of {Q.size} ({np.mean(np.isfinite(Q)):.0%})')
R=np.hypot(*np.meshgrid(xf,yf)); TH=[0,1,2,3,4,6,8,10,12,15]
prof=[np.nanmedian(Ff[np.abs(R-t)<0.5]) if np.isfinite(Ff[np.abs(R-t)<0.5]).sum()>=3 else np.nan for t in TH]
print('   radial median (dB) at '+' '.join(f'{t}' for t in TH)+' deg: '+' '.join(f'{p:.1f}' for p in prof))
np.savez_compressed(f'{OUT}/pattern_{grp}.npz',full=Ff,full_raw=Fraw,filled=Ffill,quadrant=Q,count=Nq,daz_deg=xf,del_deg=yf,combined=comb,count_combined=cnt,xa=xa,ye=ye,
    note=f'{grp}: dB at the RGB-D distance per beam; offsets from the specular direction (RGB-D surface normal); full = filled + smoothed (sigma 1 cell); 11/13 calibration'
         +('; cloth fold highlights replaced by the 7x7 local median' if kind=='cloth' else ''))
fig,ax=plt.subplots(1,4,figsize=(26,6.5)); ext=[xa[0]-SA/2,xa[-1]+SA/2,ye[0]-SE/2,ye[-1]+SE/2]; extf=[xf[0]-SA/2,xf[-1]+SA/2,yf[0]-SE/2,yf[-1]+SE/2]
for a,(M,t,e_,cm,lim) in zip(ax,((comb,'measured, captures averaged',ext,'turbo',(90,125)),(cnt.astype(float),'captures per cell',ext,'viridis',(0,len(scans))),(Ff,'mirrored, filled, smoothed',extf,'turbo',(90,125)))):
    im=a.imshow(np.where(M==0,np.nan,M) if t.startswith('captures') else M,origin='lower',extent=e_,cmap=cm,vmin=lim[0],vmax=lim[1],interpolation='nearest',aspect='equal'); plt.colorbar(im,ax=a,shrink=0.8)
    a.axhline(0,c='w',lw=.6,ls='--'); a.axvline(0,c='w',lw=.6,ls='--'); a.set_title(t); a.set_xlabel('azimuth from specular (deg)'); a.set_ylabel('elevation from specular (deg)')
a=ax[3]; a.plot(TH,prof,'-o',c='k'); a.set_xlabel('angle from specular (deg)'); a.set_ylabel('dB (median at that angle)'); a.grid(alpha=.3); a.set_title('radial profile')
fig.suptitle(f'{grp}: reflection pattern at the RGB-D distance (11/13 calibration)',fontsize=14); plt.savefig(f'{OUT}/pattern_{grp}.jpg',dpi=60,bbox_inches='tight')
