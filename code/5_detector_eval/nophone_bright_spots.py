'''
Are there more "unreasonable" strong spots on the EMPTY body in the new data (sets 17-26) than in sets 1-16?
Same metrics and thresholds as stripe_compare.py (the fever-patch check), applied to the no-phone scans only:
  stripe contrast = median dB in the centre band (|l|<0.35, h 0.15-0.50) minus median dB of the torso sides (0.45<|l|<0.95)
  concentration   = share of the scan's brightest 10% points that fall in the centre band
  strong jumps    = share of centre-band points that differ from a neighbour by >= 12 dB
plus two extra counts that do not depend on the centre band:
  hot spots       = points >= 15 dB above the scan's median (whole body, head/feet excluded: h 0.1-0.9)
  hot spots/100   = the same per 100 body points (point density differs with distance)
Sets 1-16: light-grey sweatshirt, 2.5-3.0 m.  Sets 17-26: white T-shirt, 3.5-4.8 m.
'''
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
OLD = '/home/claude/sys1115/pointnet_phone_v4/data4_2d'; NEW = '/home/claude/sys1115/heldout_17_26/run/data5_2d'
NEWN = {17:'3.6m_n17',18:'3.5m_n18',19:'3.6m_n19',20:'3.9m_n20',21:'3.6m_n21',22:'3.7m_n22',23:'3.7m_n23',24:'3.8m_n24',25:'4.4m_n25',26:'4.8m_n26'}
def body_coords(xy):
    y0, y1 = np.percentile(xy[:, 1], [1, 99]); h = (xy[:, 1] - y0) / (y1 - y0); l = np.zeros(len(xy))
    for i, (x, y) in enumerate(xy):
        b = np.abs(xy[:, 1] - y) < 0.03
        if b.sum() < 5: b = np.abs(xy[:, 1] - y) < 0.08
        lo, hi = np.percentile(xy[b, 0], [5, 95]); l[i] = (x - (lo + hi) / 2) / max((hi - lo) / 2, 0.05)
    return h, l
def metrics(path):
    d = np.load(path); xy = d['xy']; db = d['db']
    h, l = body_coords(xy); _, nn = cKDTree(xy).query(xy, k=9); jump = np.max(np.abs(db[:, None] - db[nn[:, 1:]]), 1)
    band = (h > 0.15) & (h < 0.5); cen = band & (np.abs(l) < 0.35); side = band & (np.abs(l) > 0.45) & (np.abs(l) < 0.95)
    t = np.percentile(db, 90); br = db >= t; mid = (h > 0.1) & (h < 0.9)
    hot = mid & (db >= np.median(db) + 15)
    return dict(contrast=np.median(db[cen]) - np.median(db[side]), conc=(br & cen).sum() / br.sum(), jump=np.mean(jump[cen] >= 12),
                hot=int(hot.sum()), hot100=100 * hot.sum() / mid.sum(), n=len(db), xy=xy, rel=db - np.median(db), h=h, l=l, b=br)
M = {f'n{k:02d}': metrics(f'{OLD}/2.5m_n{k:02d}.npz') for k in range(1, 17)}
M.update({f'n{k}': metrics(f'{NEW}/{s}.npz') for k, s in NEWN.items()})
groups = (('Sets 1-10 (Nov 10, light grey, 2.5 m)', [f'n{k:02d}' for k in range(1, 11)]),
          ('Sets 11-16 (Nov 11, light grey, 3.0 m)', [f'n{k:02d}' for k in range(11, 17)]),
          ('Sets 17-26 (new, white T-shirt, 3.5-4.8 m)', [f'n{k}' for k in range(17, 27)]))
lines = ['Reference (first fever-patch check): Oct no patches, no-phone: stripe +3.2 dB | bright in centre 40% | jumps 16%;  Nov 10 patches: +2.2 dB | 25% | 14%', '']
for nm, ss in groups:
    a = lambda k: np.array([M[s][k] for s in ss])
    lines.append(f'{nm:44s} n={len(ss):2d} | stripe contrast {np.median(a("contrast")):+5.1f} dB | bright pts in centre band {np.median(a("conc")):.0%} | '
                 f'strong jumps in centre {np.median(a("jump")):.0%} | hot spots (>=15 dB over median) {np.median(a("hot100")):.1f} per 100 pts')
lines.append(''); lines.append('per scan: ' + '  '.join(f'{s}: {M[s]["hot100"]:.1f}' for s in M))
open('/home/claude/sys1115/heldout_17_26/patch_check/nophone_bright_spots.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
# figure 1: every no-phone scan, dB relative to its own median, one shared colour scale; hot spots circled
fig, ax = plt.subplots(2, 13, figsize=(39, 13))
order = [f'n{k:02d}' for k in range(1, 17)] + [f'n{k}' for k in range(17, 27)]
for a, s in zip(ax.flat, order):
    m = M[s]; o = np.argsort(m['rel'])
    sc = a.scatter(m['xy'][o, 0], m['xy'][o, 1], c=m['rel'][o], s=7 if s.startswith('n0') or s in ('n10','n11','n12','n13','n14','n15','n16') else 14, cmap='magma', vmin=-10, vmax=20)
    hot = (m['rel'] >= 15) & (m['h'] > 0.1) & (m['h'] < 0.9); a.scatter(m['xy'][hot, 0], m['xy'][hot, 1], s=60, facecolors='none', edgecolors='cyan', lw=1)
    k = int(s[1:]); tag = 'light grey 2.5 m' if k <= 10 else ('light grey 3.0 m' if k <= 16 else 'white, new')
    a.set_title(f'Set {k} no phone\n{tag}\nhot {m["hot100"]:.1f}/100 pts', fontsize=12); a.invert_yaxis(); a.set_aspect('equal'); a.axis('off')
fig.colorbar(sc, ax=ax, shrink=0.6, label='dB relative to the scan median (cyan = 15 dB or more above median)')
fig.suptitle('No-phone scans, sets 1-26: same processing, same colour scale', fontsize=18)
fig.savefig('/home/claude/sys1115/heldout_17_26/patch_check/nophone_maps_1_26.png', dpi=60, bbox_inches='tight'); plt.close(fig)
# figure 2: where on the body the brightest 10% points sit, per group (same map as the first fever-patch check)
HB = np.linspace(0, 1, 14); LB = np.linspace(-1.2, 1.2, 13)   # coarser cells: the new scans have ~half the points
fig, ax = plt.subplots(1, 3, figsize=(18, 7))
for a, (nm, ss) in zip(ax, groups):
    N = sum(np.histogram2d(M[s]['h'], M[s]['l'], [HB, LB])[0] for s in ss); B = sum(np.histogram2d(M[s]['h'][M[s]['b']], M[s]['l'][M[s]['b']], [HB, LB])[0] for s in ss)
    im = a.imshow(np.where(N >= 8, B / np.maximum(N, 1) / 0.1, np.nan), extent=[LB[0], LB[-1], 1, 0], aspect=1.4, cmap='magma', vmin=0, vmax=3)
    a.set_title(nm, fontsize=12); a.set_xlabel('left-right on the body (body half-widths)'); a.set_ylabel('height on body (0 = top)')
    a.add_patch(plt.Rectangle((-0.35, 0.15), 0.7, 0.35, fill=False, ec='c', lw=1.5, ls='--'))
fig.colorbar(im, ax=ax, shrink=0.7, label='how often a point is among the brightest 10% (x average)')
fig.savefig('/home/claude/sys1115/heldout_17_26/patch_check/bright_location_groups.png', dpi=80, bbox_inches='tight')
