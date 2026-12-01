# Held-out gallery: frozen-system score maps for sets 17-26 (concealed on top, empty body of the same pose below)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from system_score import system, top3
rows = json.load(open('../heldout_results_27_35.json'))
def box(P):
    c0 = P.mean(0); _, _, Vt = np.linalg.svd(P - c0); pr = (P - c0) @ Vt.T; lo = pr.min(0) - 0.01; hi = pr.max(0) + 0.01
    return np.array([c0 + a * Vt[0] + b * Vt[1] for a, b in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
def panel(a, s, bx, ls):
    d = np.load(f'data5_2d/{s}.npz'); C, sc = system(s); t = top3(C, sc)
    a.scatter(d['xy'][:, 0], d['xy'][:, 1], c='0.88', s=4)
    lo, hi = np.percentile(sc, [50, 99.7]); a.scatter(C[:, 0], C[:, 1], c=sc, s=10, cmap='magma', vmin=lo, vmax=hi, marker='s')
    a.add_patch(Polygon(bx, closed=True, fill=False, ec='cyan', lw=2, ls=ls))
    for q, i in enumerate(t): a.plot(*C[i], 'o', mfc='none', mec=['lime', 'yellow', 'orange'][q], ms=13, mew=2)
    a.invert_yaxis(); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
fig, ax = plt.subplots(2, 9, figsize=(27, 11))
for j, r in enumerate(rows):
    c = r['scene']; n = c.replace('_c', '_n'); d = np.load(f'data5_2d/{c}.npz'); bx = box(d['xy'][d['label'] == 1])
    panel(ax[0, j], c, bx, '-'); panel(ax[1, j], n, bx, ':')
    res = 'HIT' if r['top1'] else ('top-3 hit' if r['top3'] else 'miss')
    ax[0, j].set_title(f"Set {r['set']} ({c.split('_')[0]}, {r['under']})\n{res}, {r['top1_cm']:.0f} cm", fontsize=12)
    ax[1, j].set_title(f"Set {r['set']} empty body", fontsize=12)
hl = [Line2D([], [], color='cyan', lw=2, label='phone (camera)'), Line2D([], [], color='cyan', lw=2, ls=':', label='where the phone is (empty-body row)'),
      Line2D([], [], ls='none', marker='o', mfc='none', mec='lime', ms=10, mew=2, label='top 1 guess'),
      Line2D([], [], ls='none', marker='o', mfc='none', mec='yellow', ms=10, mew=2, label='top 2'),
      Line2D([], [], ls='none', marker='o', mfc='none', mec='orange', ms=10, mew=2, label='top 3')]
fig.legend(handles=hl, loc='lower center', ncol=5, fontsize=12, frameon=False)
fig.suptitle('Held-out test, sets 27-35 (white T-shirt, 2.5-2.9 m): frozen system, 4 features, equal weights', fontsize=15)
plt.tight_layout(rect=(0, 0.05, 1, 0.95)); plt.savefig('../heldout_gallery_27_35.png', dpi=110, facecolor='white')
