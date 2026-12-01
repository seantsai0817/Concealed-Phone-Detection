# v3 (2026-11-15): v2 features over the v3 search windows (windows_v3.SHAPES: base 3 + tilted +-30/+-60 deg + bigger 12x20/20x12 cm); writes data5_2d/feat_v3_<scene>.npz
'''
All window features for sets 1-16 (concealed + no-phone), same 2 cm spots and 3 window shapes as reflection2d_test.py.
NEW pattern score "local" (Sean's idea, Nov 11): the phone and the cloth right around it share the same 2D angle (continuous surface),
  so the angle is inferred from the RADAR brightness of the 6 cm ring with the board's cloth-only pattern C(d_az,d_el),
  and the window is then tested against the phone-under-cloth pattern P at that same angle:
     H1: ring ~ C(o)+a, window ~ P(o)+a        H0: ring ~ C(o)+a, window ~ C(o)+a
     LLR = log sum_o prior(o) p(ring|o) p(win|H1,o) - log sum_o prior(o) p(ring|o) p(win|H0,o)
  prior(o): loose Gaussian (sd 8 deg/axis) around the camera's 2D offset; a = scan offset (board vs body level) = median(ring - C(camera o));
  C,P beyond the measured box are clamped to the edge (diffuse: flat beyond ~8 deg). Also stores the inferred angle.
Other features per (spot, shape): absolute median / power-mean, similar-angle z, window-ring contrast, std, peak-to-median, gap (max dB jump to the
  8 nearest points), strong-edge fraction (gap>=12 dB), ring gap contrast, density, distance to body outline, camera incidence + spread,
  1D and 2D pattern LLR (reflection2d_test.py), bright-blob size/shape (points >= 3 dB above their 15 cm neighbourhood, linked within 4.5 cm):
  blob points, width, height, aspect, mismatch to a 7x14 cm phone.
  out: data5_2d/feat_<scene>.npz  F [spots,3,NF], names, C, dist
'''
import sys, numpy as np
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
from scipy.interpolate import RegularGridInterpolator as RGI
sys.path.insert(0,'results_unseen_test'); import reflection2d_v2 as R   # v2: new system pattern (reflection_pattern_system)
QC=R.quad(R.CF); QP=R.quad(R.PF)
iC=RGI((R.ge,R.ga),QC,bounds_error=False,fill_value=None); iP=RGI((R.ge,R.ga),QP,bounds_error=False,fill_value=None)
def CP(e,a):
    P=np.stack([np.clip(np.abs(e),0,R.ge[-1]),np.clip(np.abs(a),0,R.ga[-1])],-1); return iC(P),iP(P)
SH=None; RING=0.06
NAMES=['abs_med','abs_pm','z_med','ring_contrast','ring_contrast_pm','std','peak2med','gap','strongfrac','ring_gap','density','edge_cm',
       'inc','inc_std','llr_1d','llr_2d','llr_local','local_angle','local_gain','blob_n','blob_w','blob_h','blob_aspect','blob_mismatch','llr_ring','llr_ring_nocam','ring_angle','gain_free','llr_free','angle_free']
GR=np.arange(-12,12.01,1.0); GA,GE=[g.ravel() for g in np.meshgrid(GR,GR,indexing='ij')]
def blobs(xy,db):
    T=cKDTree(xy); nb=T.query_ball_point(xy,0.15); loc=np.array([np.median(db[n]) for n in nb]); br=db-loc>=3
    idx=np.where(br)[0]; lab=np.full(len(xy),-1)
    if len(idx):
        P=cKDTree(xy[idx]).sparse_distance_matrix(cKDTree(xy[idx]),0.045); _,l=connected_components(P,directed=False); lab[idx]=l
    st={}
    for l in np.unique(lab[lab>=0]):
        p=xy[lab==l]; w=(np.ptp(p[:,0])+0.03)*100; h=(np.ptp(p[:,1])+0.03)*100
        st[l]=(len(p),w,h,max(w,h)/min(w,h),min(abs(w-7)+abs(h-14),abs(w-14)+abs(h-7)))
    return lab,st
import windows_v3 as WV
WIN=np.load('data5_2d/_windows_v3.npy',allow_pickle=True).item()
def run(s):
    w=WIN[s]; d=np.load(f'data5_2d/{s}.npz'); xy=d['xy']; db=d['db']; C=w['C']
    _,nn=cKDTree(xy).query(xy,k=9); gap=np.max(np.abs(db[:,None]-db[nn[:,1:]]),1)
    o=xy.min(0)-0.05; ij=np.floor((xy-o)/0.01).astype(int); shp=ij.max(0)+6; B=np.zeros(shp,bool); B[ij[:,0],ij[:,1]]=True
    B=binary_fill_holes(binary_closing(B,np.ones((5,5)),iterations=2)); Dt=distance_transform_edt(B); cij=np.floor((C-o)/0.01).astype(int)
    edge=Dt[np.clip(cij[:,0],0,shp[0]-1),np.clip(cij[:,1],0,shp[1]-1)]
    lab,st=blobs(xy,db)
    dx=xy[None,:,0]-C[:,None,0]; dy=xy[None,:,1]-C[:,None,1]
    s1=R.score_all(w,'med','1d',5) if hasattr(R,'score_all') else None
    F=np.full((len(C),len(WV.SHAPES),len(NAMES)),np.nan)
    # pattern LLRs per shape (1D, 2D) re-done here without the spot max
    def llr(var):
        x=w['med']; B_,S_=w['B_med'],w['S_med']; z=x-B_
        if var=='1d':
            grid=np.arange(-30,30.01,1.0); g=R.g1(w['inc'][...,None]+grid); sd=np.sqrt(25+np.nan_to_num(w['saz'])**2)
            lp=-0.5*(grid/sd[...,None])**2; lp-=logsumexp(lp,-1,keepdims=True); return logsumexp(g*(z[...,None]-g/2)/S_[...,None]**2+lp,-1)
        a=w['daz'][...,None]+R.GA; e=w['del'][...,None]+R.GE; g=R.g2(e,a,'zero')
        sa=np.sqrt(25+np.nan_to_num(w['saz'])**2); se=np.sqrt(25+np.nan_to_num(w['sel'])**2)
        lp=-0.5*((R.GA/sa[...,None])**2+(R.GE/se[...,None])**2); lp-=logsumexp(lp,-1,keepdims=True)
        return logsumexp(g*(z[...,None]-g/2)/S_[...,None]**2+lp,-1)
    L1=llr('1d'); L2=llr('2d')
    for k,(hw,hh,ang) in enumerate(WV.SHAPES):
        W=WV.inside(dx,dy,hw,hh,ang); Rg=WV.inside(dx,dy,hw,hh,ang,RING)&~W; ok=(W.sum(1)>=6)&(Rg.sum(1)>=6)
        A=np.where(W,db[None,:],np.nan); Ar=np.where(Rg,db[None,:],np.nan); G=np.where(W,gap[None,:],np.nan); Gr=np.where(Rg,gap[None,:],np.nan)
        with np.errstate(all='ignore'):
            med=np.nanmedian(A,1); pm=10*np.log10(np.nanmean(10**(A/10),1)); rmed=np.nanmedian(Ar,1); rpm=10*np.log10(np.nanmean(10**(Ar/10),1))
            std=np.nanstd(A,1); p2m=np.nanmax(A,1)-med; gm=np.nanmean(G,1); sf=(W&(gap[None,:]>=12)).sum(1)/np.maximum(W.sum(1),1); rg=np.nanmean(Gr,1)
        # local-angle matching
        a0=w['daz'][:,k]; e0=w['del'][:,k]; ca,_=CP(e0,a0); off=np.nanmedian(rmed-ca)
        sr=max(1.5,1.4826*np.nanmedian(np.abs(rmed-ca-off-np.nanmedian(rmed-ca-off)))); sx=max(1.5,1.4826*np.nanmedian(np.abs(med-ca-off-np.nanmedian(med-ca-off))))
        aa=a0[:,None]+GA; ee=e0[:,None]+GE; Cg,Pg=CP(ee,aa); lp=-0.5*((GA/8.0)**2+(GE/8.0)**2)
        lr=-0.5*((rmed[:,None]-Cg-off)/sr)**2+lp
        h1=lr-0.5*((med[:,None]-Pg-off)/sx)**2; h0=lr-0.5*((med[:,None]-Cg-off)/sx)**2
        loc=logsumexp(h1,1)-logsumexp(h0,1); post=np.exp(h1-logsumexp(h1,1,keepdims=True))
        ang=(post*np.hypot(aa,ee)).sum(1); lg=(post*(Pg-Cg)).sum(1)
        # cleaner version: angle from the RING only, then test the window-minus-ring difference d against the gain at that angle
        #   H0 (no phone): d ~ N(0, sd)   H1: d ~ N(g(o), sd),  p(o | ring) from the cloth pattern; with / without the camera prior
        dd=med-rmed; sd=max(1.0,1.4826*np.nanmedian(np.abs(dd-np.nanmedian(dd)))); gg=Pg-Cg; L0=-0.5*(dd/sd)**2
        outs=[]
        for pri in (lp,np.zeros_like(lp)):
            q=-0.5*((rmed[:,None]-Cg-off)/sr)**2+pri; q-=logsumexp(q,1,keepdims=True)
            outs.append(logsumexp(q-0.5*((dd[:,None]-gg)/sd)**2,1)-L0)
        q=-0.5*((rmed[:,None]-Cg-off)/sr)**2+lp; q=np.exp(q-logsumexp(q,1,keepdims=True)); rang=(q*np.hypot(aa,ee)).sum(1)
        # CAMERA-FREE version: angle grid over |d_az|,|d_el| 0..20 deg (not centred on the camera), flat prior,
        #   scan level offset from the radar only: 99th percentile of ring brightness = cloth pattern at 0 deg (some body spot faces the radar)
        FA,FE=[g.ravel() for g in np.meshgrid(np.arange(0,20.1,1.0),np.arange(0,20.1,1.0),indexing='ij')]; Cf,Pf=CP(FE,FA)
        offf=np.nanpercentile(rmed,99)-Cf.max()
        qf=-0.5*((rmed[:,None]-Cf[None,:]-offf)/sr)**2; qf-=logsumexp(qf,1,keepdims=True); gf=(Pf-Cf)[None,:]
        llrf=logsumexp(qf-0.5*((dd[:,None]-gf)/sd)**2,1)-L0
        hf=qf-0.5*((dd[:,None]-gf)/sd)**2; pf=np.exp(hf-logsumexp(hf,1,keepdims=True)); gainf=(pf*gf).sum(1); angf=(pf*np.hypot(FA,FE)[None,:]).sum(1)
        # blob under the window: the blob of the brightest window point
        bl=np.full((len(C),5),np.nan); bl[:,0]=0
        for i in np.where(ok)[0]:
            m=np.where(W[i])[0]; j=m[np.argmax(db[m])]
            if lab[j]>=0: bl[i]=st[lab[j]]
        F[:,k]=np.stack([med,pm,(med-w['B_med'][:,k])/w['S_med'][:,k],med-rmed,pm-rpm,std,p2m,gm,sf,gm-rg,W.sum(1)/(4*hw*hh*1e4),edge,
                         w['inc'][:,k],np.nan_to_num(np.hypot(w['saz'][:,k],w['sel'][:,k])),L1[:,k],L2[:,k],loc,ang,lg,*bl.T,outs[0],outs[1],rang,gainf,llrf,angf],1)
        F[~ok,k]=np.nan
    np.savez_compressed(f'data5_2d/feat_v3_{s}.npz',F=F.astype(np.float32),names=np.array(NAMES),C=C,dist=w['dist'],skip=w['skip'],ph=w['ph'])
    print(s,'spots',len(C),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]: run(s)
