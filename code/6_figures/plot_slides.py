'''Slide figures: radar score map only, frozen system (frozen_reference.json). Succeeded: 22, 26, 28. Failed: 23, 27, 33.'''
import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
import full_run as FR
SEL = json.load(open('frozen_reference.json')); model = FR.fit('M0', 'base3', [])
COL = ['lime', 'yellow', 'orange']
def panel(a, k):
    rec = [x for x in SEL['held_records'] if x['set'] == k][0]
    s = [x for x in FR.S if x['set'] == k and x['kind'] == 'c'][0]
    d = np.load(f"/home/claude/sys1115/heldout_17_26/run/data5_2d/{s['scene']}.npz"); xy, L = d['xy'], d['label'] == 1
    sc = FR.score(model, s, 'base3'); t = FR.top3(s['C'], sc); C = s['C']
    a.scatter(xy[:, 0], xy[:, 1], c='0.85', s=5)
    lo, hi = np.percentile(sc, [50, 99.7]); a.scatter(C[:, 0], C[:, 1], c=sc, s=16, cmap='magma', vmin=lo, vmax=hi, marker='s')
    h = ConvexHull(xy[L]); P = np.vstack([xy[L][h.vertices], xy[L][h.vertices[:1]]]); a.plot(P[:, 0], P[:, 1], c='cyan', lw=2.5)
    for q, i in enumerate(t): a.plot(*C[i], 'o', mfc='none', mec=COL[q], ms=[20, 14, 14][q], mew=[3, 2, 2][q])
    a.invert_yaxis(); a.set_aspect('equal'); a.axis('off')
    res = 'top-1 hit' if rec['top1'] else ('top-3 hit' if rec['top3'] else 'miss')
    a.set_title(f"Set {k}  ({rec['dist']} m, under {rec['under']})\n{res}, #1 guess {rec['top1_cm']:.1f} cm from phone", fontsize=14)
LEG = [Line2D([], [], color='cyan', lw=2.5, label='true phone outline'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='lime', ms=14, mew=3, label='guess #1'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='yellow', ms=11, mew=2, label='guess #2'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='orange', ms=11, mew=2, label='guess #3')]
for name, sets, title in (('succeeded', (22, 26, 28), 'Held-out sets: phone located'), ('failed', (23, 27, 33), 'Held-out sets: phone not located first try')):
    fig, ax = plt.subplots(1, 3, figsize=(14, 8.5))
    for a, k in zip(ax, sets): panel(a, k)
    fig.suptitle(title, fontsize=17); fig.legend(handles=LEG, loc='lower center', ncol=4, frameon=False, fontsize=13)
    plt.tight_layout(rect=(0, 0.06, 1, 0.95)); plt.savefig(f'plots/slides_{name}.png', dpi=150, facecolor='white'); plt.close()
print('ok')
