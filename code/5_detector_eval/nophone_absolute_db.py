# All no-phone scans (sets 1-26) in ABSOLUTE radar power, one shared colour scale (same 95-128 dB scale as the earlier slides).
# Points at or above 120 dB are circled in cyan.  Sets 1-16: light grey, 2.5/3.0 m (data4_2d); sets 17-26: white T-shirt, 3.5-4.8 m (data5_2d).
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OLD='/home/claude/sys1115/pointnet_phone_v4/data4_2d'; NEW='/home/claude/sys1115/heldout_17_26/run/data5_2d'
NEWN={17:'3.6m_n17',18:'3.5m_n18',19:'3.6m_n19',20:'3.9m_n20',21:'3.6m_n21',22:'3.7m_n22',23:'3.7m_n23',24:'3.8m_n24',25:'4.4m_n25',26:'4.8m_n26'}
HOT=120.0
fig,ax=plt.subplots(2,13,figsize=(46,16)); stats=[]
for a,k in zip(ax.flat,range(1,27)):
    f=f'{OLD}/2.5m_n{k:02d}.npz' if k<=16 else f'{NEW}/{NEWN[k]}.npz'; d=np.load(f); xy,db=d['xy'],d['db']; o=np.argsort(db)
    sc=a.scatter(xy[o,0],xy[o,1],c=db[o],s=8 if k<=16 else 16,cmap='magma',vmin=95,vmax=128)
    hot=db>=HOT; a.scatter(xy[hot,0],xy[hot,1],s=70,facecolors='none',edgecolors='cyan',lw=1.2)
    tag='grey 2.5m' if k<=10 else ('grey 3.0m' if k<=16 else f'white {NEWN[k].split("_")[0]}')
    a.set_title(f'Set {k}, {tag}\n{hot.sum()} pts >=120 dB',fontsize=14)
    a.invert_yaxis(); a.set_aspect('equal'); a.axis('off'); stats.append((k,np.median(db),np.percentile(db,99),db.max(),int(hot.sum())))
fig.colorbar(sc,ax=ax,shrink=0.6,label='radar power [dB] (absolute, shared scale); cyan = 120 dB or more')
fig.suptitle('No-phone scans, sets 1-26: absolute radar power, same processing, same colour scale',fontsize=18)
fig.savefig('nophone_absolute_db_1_26.png',dpi=60,bbox_inches='tight')
with open('nophone_absolute_db_1_26.txt','w') as f:
    f.write('set  median_dB  99th_pct_dB  max_dB  points>=120dB\n')
    for s in stats: f.write('%3d  %8.1f  %10.1f  %6.1f  %5d\n'%s)
print(open('nophone_absolute_db_1_26.txt').read())
