# Phones placed at the belly / waist / hip (more than 1/3 of the way down the body), sets 17-35 (Nov 21-22).
# For each: concealed scan and the empty body of the same pose, absolute radar power on one shared scale, phone outline from the camera.
# Numbers: radar power at the phone (points inside the phone outline + 2 cm) with the phone vs the same place on the empty body.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import cKDTree
from matplotlib.colors import LinearSegmentedColormap
BGR = LinearSegmentedColormap.from_list('bgr', ['#0000cc', '#00aa00', '#dd0000'])   # blue (weak) -> green -> red (strong)
R = json.load(open('../heldout_results.json')) + json.load(open('../heldout_results_27_35.json'))
def hpos(d):
    y = d['xy'][:, 1]; y0, y1 = np.percentile(y, [1, 99]); return np.median((y[d['label'] == 1] - y0) / (y1 - y0))
def box(P):
    c0 = P.mean(0); _, _, Vt = np.linalg.svd(P - c0); pr = (P - c0) @ Vt.T; lo = pr.min(0) - 0.01; hi = pr.max(0) + 0.01
    return np.array([c0 + a * Vt[0] + b * Vt[1] for a, b in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
W = []
for r in R:
    d = np.load(f"data5_2d/{r['scene']}.npz"); h = hpos(d)
    if h > 0.33: W.append((r, d, h))
W.sort(key=lambda x: x[0]['set'])
fig, ax = plt.subplots(2, len(W), figsize=(3.4 * len(W), 11)); lines = []
for j, (r, d, h) in enumerate(W):
    n = np.load(f"data5_2d/{r['scene'].replace('_c', '_n')}.npz"); P = d['xy'][d['label'] == 1]; bx = box(P)
    near_c = cKDTree(P).query(d['xy'])[0] <= 0.02; near_n = cKDTree(P).query(n['xy'])[0] <= 0.02
    pc, pn = np.median(d['db'][near_c]), np.median(n['db'][near_n]); mc, mn = d['db'][near_c].max(), n['db'][near_n].max()
    for a, x, ls, tt in ((ax[0, j], d, '-', f"Set {r['set']} with phone\n{r['under']}, {h:.2f} down body"), (ax[1, j], n, ':', f"Set {r['set']} empty\nphone {pc - pn:+.1f} dB")):
        o = np.argsort(x['db']); sc = a.scatter(x['xy'][o, 0], x['xy'][o, 1], c=x['db'][o], s=10, cmap=BGR, vmin=95, vmax=128)
        a.add_patch(Polygon(bx, closed=True, fill=False, ec='black', lw=2.2, ls=ls)); a.set_title(tt, fontsize=11)
        a.invert_yaxis(); a.set_aspect('equal'); a.axis('off')
    lines.append(f"set {r['set']:2d} ({r['under']:8s}, {h:.2f} down): phone spot median {pc:5.1f} dB vs empty {pn:5.1f} dB ({pc - pn:+5.1f}); max {mc:5.1f} vs {mn:5.1f} ({mc - mn:+5.1f}); "
                 f"top-1 {'HIT' if r['top1'] else 'miss'}")
fig.colorbar(sc, ax=ax, shrink=0.6, label='radar power [dB], shared scale')
fig.suptitle('Phones at the belly / waist / hip, sets 17-35: with phone (top) vs empty body of the same pose (bottom)', fontsize=15)
fig.savefig('../waist_phones_17_35.png', dpi=80, bbox_inches='tight')
# chest phones for comparison (numbers only)
lines.append(''); lines.append('chest phones (less than 1/3 down the body), for comparison:')
for r in R:
    d = np.load(f"data5_2d/{r['scene']}.npz"); h = hpos(d)
    if h <= 0.33:
        n = np.load(f"data5_2d/{r['scene'].replace('_c', '_n')}.npz"); P = d['xy'][d['label'] == 1]
        pc = np.median(d['db'][cKDTree(P).query(d['xy'])[0] <= 0.02]); pn = np.median(n['db'][cKDTree(P).query(n['xy'])[0] <= 0.02])
        lines.append(f"set {r['set']:2d} ({h:.2f} down): phone spot {pc - pn:+5.1f} dB vs empty body; top-1 {'HIT' if r['top1'] else 'miss'}")
open('../waist_phones_17_35.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
