'''
Body regions where a phone is very unlikely to be hidden, per scan, from the radar body crop only (no labels, no camera image needed).
Camera frame: x right, y down (m). The radar body crop runs from the top of the head to about the ankles (checked on photos).
  head/neck   : above the shoulder line minus 4 cm; shoulder line = first height below the neck (narrowest point in the top 25%) where the body reaches 75% of the torso width, clamped to 8-13% of the span
  lower legs  : below the knees, at 72% of the head-to-ankle span (standard body proportions, checked on photos)
  torso centre: (optional) |lateral| < CENTRE half-widths between the shoulder line and the hips (52% of the span)
'''
import numpy as np
def regions(xy, C, centre=0.25):
    y=xy[:,1]; ytop=np.percentile(y,0.5); ybot=np.percentile(y,99.5); H=ybot-ytop
    ys=np.arange(ytop,ybot,0.01); wid=np.full(len(ys),np.nan); mid=np.full(len(ys),np.nan)
    for i,yy in enumerate(ys):
        b=np.abs(y-yy)<0.02
        if b.sum()>=5: lo,hi=np.percentile(xy[b,0],[5,95]); wid[i]=hi-lo; mid[i]=(lo+hi)/2
    hh=(ys-ytop)/H
    Wt=np.nanmedian(wid[(hh>0.25)&(hh<0.40)])
    top=np.where((hh>0.03)&(hh<0.25)&np.isfinite(wid))[0]
    neck=top[np.argmin(wid[top])] if len(top) else int(np.argmin(np.abs(hh-0.12)))      # fallback for sparse tops
    sh_i=[i for i in range(neck,len(ys)-2) if np.all(wid[i:i+3]>=0.75*Wt)]; y_sh=ys[sh_i[0]] if sh_i else ytop+0.18*H
    # robustness: the detected shoulder line sits at 9-17% of the span in 90% of scans (median 11%) but can jump when
    # clothing bulges; clamp it to 8-13% and stop the head/neck region 4 cm ABOVE it, so a phone just under the collar is kept
    y_sh=ytop+np.clip((y_sh-ytop)/H,0.08,0.13)*H-0.04
    y_knee=ytop+0.72*H; y_hip=ytop+0.52*H
    cy=C[:,1]; cm=np.interp(cy,ys,np.nan_to_num(mid,nan=np.nanmedian(mid))); cw=np.interp(cy,ys,np.nan_to_num(wid,nan=Wt))/2
    lat=(C[:,0]-cm)/np.maximum(cw,0.05)
    R=dict(head_neck=cy<y_sh, lower_legs=cy>y_knee, torso_centre=(cy>=y_sh)&(cy<y_hip)&(np.abs(lat)<centre))
    return R, dict(y_top=ytop,y_neck=ys[neck],y_shoulder=y_sh,y_hip=y_hip,y_knee=y_knee,span=H)
