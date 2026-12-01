'''
Per-BEAM value on the surface (cloth torso / phone board), measured at the RGB-D distance (Sean, 11/14-15):
  1. surface plane: robust plane fit to the RGB-D points of the region (colour-camera frame)
  2. region in surface coordinates (right/up along the plane, metres). Where the region reaches the image top (cloth or brackets above the
     RGB-D field of view) it is extended upward to its full size, taken from the captures where it is fully visible:
       phone board: bracket height from light_grey1/2 ; cloth torso: torso-box height from captures 1-3 of the same shirt.
     Inside the camera view a beam belongs to the region by the pixel mask; above the view by the extended plane box.
  3. every radar beam (|az|<=30 deg) is intersected with the plane -> expected range = geometric range + radar-minus-RGB-D offset
     (median dr of the detected points on the surface in the visible region)
  4. value = range power (same dB as ptc_reflect) of the strongest bin within +-1 bin (+-6.8 cm) of the expected range
     -> every beam through the region gets a value, detected or not (no 40 cm thickness: other ranges are ignored)
  calibration: rgbd_radar_calib_11_13_26.npy (Sean: both datasets collected after the 11/13 calibration); env CAL=1104 for data taken before the knock (phone_reflection_pattern2, 11/05)
  out: <scan>/beams.npz
  python3 beams.py <result dir> <full-size reference scans comma-separated> <scan ...>
'''
import sys, numpy as np
sys.path.insert(0,'.')
import preprocess_radar_data_v2 as PR, torch
from visualize_rgbd_radar_v1 import load, apply_T, project_to_color, color_depth_buffer, correct_radar
res=sys.argv[1]; refs=sys.argv[2].split(','); scans=sys.argv[3:]
import os; CAL=os.environ.get('CAL','1113'); calib=load({'1104':'rgbd_radar_calib_11_4_26.npy','1113':'rgbd_radar_calib_11_13_26.npy'}[CAL]); T_inv=np.linalg.inv(calib['T_rgbd_to_radar_raw']); H0=calib['radar_angle_correction']['height_m']
def region_geom(s):
    rg=load(f'{res}/{s}/rgbd_data.npy'); M=np.load(f'{res}/{s}/region_mask.npy'); ci=rg['color_intrinsics']; zb=color_depth_buffer(rg)
    vv,uu=np.nonzero(M&np.isfinite(zb)&(zb>0.3)&(zb<20)); z=zb[vv,uu];   # (depth buffer uses 1000 for 'no depth')
    X=np.c_[(uu-ci['ppx'])/ci['fx']*z,(vv-ci['ppy'])/ci['fy']*z,z]
    keep=np.ones(len(X),bool)
    for _ in range(5):
        c=X[keep].mean(0); _,_,Vt=np.linalg.svd(X[keep]-c,full_matrices=False); n=Vt[2]; d=(X-c)@n; keep=np.abs(d)<max(3*1.4826*np.median(np.abs(d[keep])),0.01)
    n=n*np.sign(-(c@n))                                  # normal pointing back to the camera
    up=np.array([0,-1.0,0]); up=up-(up@n)*n; up/=np.linalg.norm(up); right=np.cross(up,n); right*=np.sign(right[0])
    U=(X-c)@right; V=(X-c)@up
    return dict(rg=rg,M=M,c=c,n=n,up=up,right=right,u=(np.percentile(U,0.5),np.percentile(U,99.5)),v=(np.percentile(V,0.5),np.percentile(V,99.5)),
                top_cut=vv.min()<=30,flat_rms=np.sqrt(np.mean(((X[keep]-c)@n)**2)),npx=len(X))
Href=np.median([np.ptp(region_geom(s)['v']) for s in refs]); print(f'full region height from {refs}: {100*Href:.1f} cm',flush=True)
for s in scans:
    g=region_geom(s); rg=g['rg']; ci=rg['color_intrinsics']; W,Hh=ci['width'],ci['height']; R,t=rg['depth_to_color']['R'],rg['depth_to_color']['t']
    v0,v1=g['v']; ext=g['top_cut']; v1f=v0+Href if ext else v1
    # radar data cube (|az|<=30 deg)
    src=PR.load_input(f'{res}/_input/radar/{s}.bin','power4'); rb=np.asarray(src['range_bins']); azg=np.asarray(src['az_grid']); elg=np.asarray(src['el_grid'])
    azr=np.degrees(np.asarray(src['az_bins_raw'])) if np.abs(np.asarray(src['az_bins_raw'])).max()<4 else np.asarray(src['az_bins_raw'])
    va=np.nonzero(np.abs(azr)<=30)[0]; vrm=(rb>=1.0)&(rb<=12.0); vr=np.nonzero(vrm)[0]; BIN=rb[1]-rb[0]
    P=PR.range_power(src['cubes'](va),src['fftSize'],torch.as_tensor(vrm),'cpu').numpy(); Pdb=10*np.log10(np.maximum(P,1e-30))
    IA,IE=np.meshgrid(va,np.arange(azg.shape[1]),indexing='ij'); IA=IA.ravel(); IE=IE.ravel(); a=azg[IA,IE]; e=elg[IA,IE]
    d_raw=np.c_[np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)]; org=np.array([0,0,H0])
    p1=correct_radar(calib,org+d_raw)                                               # az-scale correction (same as for the points)
    to_c=lambda X:apply_T(T_inv,X)@R.T+t; o=to_c(org[None])[0]; dirc=to_c(p1)-o; dirc/=np.linalg.norm(dirc,axis=1,keepdims=True)
    tt=((g['c']-o)@g['n'])/(dirc@g['n']); X=o+tt[:,None]*dirc                    # beam hits the plane
    Uu=(X-g['c'])@g['right']; Vv=(X-g['c'])@g['up']
    # region membership: pixel mask inside the view, plane box above it (only when the region is cut by the image top)
    zc=X[:,2]; px=ci['fx']*X[:,0]/zc+ci['ppx']; py=ci['fy']*X[:,1]/zc+ci['ppy']; inview=(px>=0)&(px<W)&(py>=0)&(py<Hh)&(tt>0)
    ipx=np.clip(px.astype(int),0,W-1); ipy=np.clip(py.astype(int),0,Hh-1)
    inreg=np.where(inview,g['M'][ipy,ipx],False)
    inbox=(Uu>=g['u'][0])&(Uu<=g['u'][1])&(Vv>=v0)&(Vv<=v1f)
    # extension = the part of the full-size box above the visible region's top edge: outside the view, or inside the view on the cloth itself
    # (cloth captures: rows near the image top were left out of the torso box because the collar is cut there)
    import os
    cm=np.load(f'{res}/{s}/cloth_mask.npy') if os.path.exists(f'{res}/{s}/cloth_mask.npy') else None
    oncloth=np.where(inview,cm[ipy,ipx],False) if cm is not None else np.zeros(len(inview),bool)
    above=ext&inbox&(Vv>v1)&((~inview)|oncloth); inreg=inreg|above
    # radar-minus-RGB-D range offset from the detected points of this capture (11/13 calibration): surface_match_1113.npz from region_points.py
    sm=np.load(f'{res}/{s}/surface_match_{CAL}.npz'); off=float(sm['offset'])
    rexp=tt+off; k=(rexp-rb[vr[0]])/BIN; kk=np.round(k).astype(int)
    cand=np.stack([np.clip(kk+j,0,len(vr)-1) for j in (-1,0,1)],1); ia=IA-va[0]
    vals=Pdb[cand,ia[:,None],IE[:,None]]; jb=np.argmax(vals,1); val=vals[np.arange(len(jb)),jb]; rbin=cand[np.arange(len(jb)),jb]+vr[0]
    # was this beam detected on the surface by the point detector?
    det=np.full(len(IA),np.nan); key={(i1,i2):j for j,(i1,i2) in enumerate(zip(IA,IE))}
    for (r0,i1,i2),dbv,on in zip(sm['ptc_idx'],sm['db'],sm['onsurf']):
        if on and (i1,i2) in key: det[key[(i1,i2)]]=dbv
    sel=inreg
    np.savez_compressed(f'{res}/{s}/beams.npz',ia=IA[sel],ie=IE[sel],az=np.degrees(a[sel]),el=np.degrees(e[sel]),dirc=dirc[sel],X=X[sel],u=Uu[sel],v=Vv[sel],
                        px=px[sel],py=py[sel],inview=inview[sel],val=val[sel],rbin=rbin[sel],rexp=rexp[sel],det=det[sel],n=g['n'],c=g['c'],up=g['up'],right=g['right'],
                        offset=off,extended=ext,v_box=(v0,v1f),u_box=g['u'],origin=o)
    nd=np.isfinite(det[sel]); 
    print(f'{s:12s}: plane flatness {100*g["flat_rms"]:.1f} cm rms, normal {np.round(g["n"],3)} | region {100*np.ptp(g["u"]):.0f} x {100*(v1f-v0):.0f} cm'
          +(f' (extended above the image by {100*(v1f-v1):.0f} cm)' if ext else '')+f' | beams in region {sel.sum()} ({(sel&~inview).sum()} above the view, {above.sum()} in the extension) | '
          f'detected on surface {nd.sum()} | value - detected dB on those: median {np.median(val[sel][nd]-det[sel][nd]):+.2f}, max {np.max(np.abs(val[sel][nd]-det[sel][nd])) if nd.any() else np.nan:.2f} | '
          f'value median {np.median(val[sel]):.1f} dB (detected only {np.median(det[sel][nd]):.1f}, not detected {np.median(val[sel][~nd]) if (~nd).any() else np.nan:.1f})',flush=True)
