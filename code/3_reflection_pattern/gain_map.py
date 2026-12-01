'''
Gain = phone board under light grey cloth (phone_reflection_pattern3) minus the light grey cloth alone, hung free (sean_cloth_reflection_pattern),
both at the RGB-D distance, fold highlights of the hung cloth replaced, 11/13 calibration. Compared with the old board gain (phone_reflection_pattern2:
phones under cloth minus cloth on the board = mostly the board itself).
  out: gain_lightgrey.npz (gain, phone, cloth, daz_deg, del_deg), gain_lightgrey.jpg
'''
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O='phone_reflection_pattern3_result'
P=np.load(f'{O}/pattern_phone_lightgrey.npz'); C=np.load(f'{O}/pattern_cloth_lightgrey.npz'); Wt=np.load(f'{O}/pattern_cloth_white.npz')
def crop(D,xa,ye):
    ia=np.isin(np.round(D['daz_deg'],3),np.round(xa,3)); ie=np.isin(np.round(D['del_deg'],3),np.round(ye,3)); return D['full'][np.ix_(ie,ia)]
xa=P['daz_deg'][np.abs(P['daz_deg'])<=min(np.abs(P['daz_deg']).max(),np.abs(C['daz_deg']).max())+1e-6]
ye=P['del_deg'][np.abs(P['del_deg'])<=min(np.abs(P['del_deg']).max(),np.abs(C['del_deg']).max())+1e-6]
Pp=crop(P,xa,ye); Cc=crop(C,xa,ye); G=Pp-Cc
np.savez_compressed(f'{O}/gain_lightgrey.npz',gain=G,phone=Pp,cloth=Cc,daz_deg=xa,del_deg=ye,note='phone board under light grey cloth minus free-hanging light grey cloth (fold highlights replaced), dB, offsets from specular (deg)')
TH=np.arange(0,15.1,0.5)
def rad(M,xa,ye): R=np.hypot(*np.meshgrid(xa,ye)); return np.array([np.nanmedian(M[np.abs(R-t)<0.5]) if np.isfinite(M[np.abs(R-t)<0.5]).sum()>=3 else np.nan for t in TH])
U='phone_reflection_pattern2_result'; o_p=np.load(f'{U}/phone_pattern_full_phone.npz'); o_c=np.load(f'{U}/phone_pattern_full_cloth.npz')
old=rad(o_p['phone_full'],o_p['daz_deg'],o_p['del_deg'])-rad(o_c['phone_full'],o_c['daz_deg'],o_c['del_deg'])
rp,rc,rw,rg=rad(Pp,xa,ye),rad(C['full'],C['daz_deg'],C['del_deg']),rad(Wt['full'],Wt['daz_deg'],Wt['del_deg']),rad(G,xa,ye)
print('angle (deg)               : '+' '.join(f'{t:5.0f}' for t in TH[::2]))
for nm,v in (('phone board + light grey',rp),('light grey cloth (hung)',rc),('white cloth (hung)',rw),('NEW gain (phone - cloth)',rg),('OLD board gain (11/05)',old)):
    print(f'{nm:26s}: '+' '.join(f'{x:5.1f}' for x in v[::2]))
ext=[xa[0]-0.165,xa[-1]+0.165,ye[0]-0.245,ye[-1]+0.245]
fig,ax=plt.subplots(1,4,figsize=(28,7))
for a,(M,t,cm,lim) in zip(ax,((Pp,'phone board under light grey cloth','turbo',(95,128)),(Cc,'light grey cloth alone (hung, folds replaced)','turbo',(95,128)),(G,'GAIN: phone - cloth (dB)','RdBu_r',(-25,25)))):
    im=a.imshow(M,origin='lower',extent=ext,cmap=cm,vmin=lim[0],vmax=lim[1],interpolation='nearest'); plt.colorbar(im,ax=a,shrink=0.8)
    a.axhline(0,c='k',lw=.5,ls='--'); a.axvline(0,c='k',lw=.5,ls='--'); a.set_title(t,fontsize=13); a.set_xlabel('azimuth from specular (deg)'); a.set_ylabel('elevation from specular (deg)')
a=ax[3]
for v,c,ls,nm in ((rp,'#d1495b','-','phone board + light grey'),(rc,'#2e86ab','-','light grey cloth (hung)'),(rw,'#8d99ae','--','white cloth (hung)'),(rg,'k','-','NEW gain'),(old,'k',':','OLD board gain (11/05)')):
    a.plot(TH,v,ls,c=c,lw=2,label=nm)
a.axhline(0,c='0.7',lw=.8); a.set_xlabel('angle from specular (deg)'); a.set_ylabel('dB (gain curves: dB difference)'); a.legend(frameon=False); a.grid(alpha=.3); a.set_title('radial medians',fontsize=13)
fig.suptitle('New reflection patterns at the RGB-D distance (11/13 calibration)',fontsize=15); plt.savefig(f'{O}/gain_lightgrey.jpg',dpi=60,bbox_inches='tight')
