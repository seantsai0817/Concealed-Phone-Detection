'''Figures for the computer-vision version of the slides (frozen equal-weight system, held-out sets).'''
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull, cKDTree
import full_run as FR
SEL = json.load(open('frozen_reference.json')); model = FR.fit('M0', 'base3', [])
RGB = '/mnt/user-data/uploads/Lab/sean_phone_detection_result5/heldout_rgb'
OUT = '/home/claude/slides_cv/fig'; import os; os.makedirs(OUT, exist_ok=True)
COL = ['lime', 'yellow', 'orange']
def load(k):
    s = [x for x in FR.S if x['set'] == k and x['kind'] == 'c'][0]
    d = np.load(f"/home/claude/sys1115/heldout_17_26/run/data5_2d/{s['scene']}.npz")
    return s, d['xy'], d['z'], d['label'] == 1
def cam(k, kind):
    g = np.load(f'{RGB}/{kind}{k}.npz'); fx, fy, cx, cy = (float(g[q]) for q in ('fx', 'fy', 'ppx', 'ppy'))
    return g['img'], (lambda P, Z: np.c_[fx * P[:, 0] / Z + cx, fy * P[:, 1] / Z + cy])
def hull(P):
    h = ConvexHull(P); return np.vstack([P[h.vertices], P[h.vertices[:1]]])
def crop(a, uv, m=0.10):
    lo, hi = uv.min(0), uv.max(0); r = m * (hi - lo).max(); a.set_xlim(lo[0] - r, hi[0] + r); a.set_ylim(hi[1] + r, lo[1] - r); a.axis('off')
def guesses(k):
    s, xy, z, L = load(k); sc = FR.score(model, s, 'base3'); t = FR.top3(s['C'], sc); G = s['C'][t]
    tree = cKDTree(xy); gz = np.array([np.median(z[tree.query_ball_point(c, 0.04)]) for c in G]); return G, gz, sc
rec = {x['set']: x for x in SEL['held_records']}

# 1. problem: concealed photo vs radar score map (set 22)
k = 22; s, xy, z, L = load(k); img, uv = cam(k, 'c'); G, gz, sc = guesses(k)
fig, ax = plt.subplots(1, 2, figsize=(9, 6.2))
ax[0].imshow(img); crop(ax[0], uv(xy, z)); ax[0].set_title('What the camera sees', fontsize=15)
C = s['C']; ax[1].scatter(xy[:, 0], xy[:, 1], c='0.85', s=5); lo, hi = np.percentile(sc, [50, 99.7])
ax[1].scatter(C[:, 0], C[:, 1], c=sc, s=16, cmap='magma', vmin=lo, vmax=hi, marker='s'); ax[1].invert_yaxis(); ax[1].set_aspect('equal'); ax[1].axis('off')
ax[1].set_title('What the radar sees', fontsize=15)
plt.tight_layout(); plt.savefig(f'{OUT}/problem.png', dpi=170, facecolor='white'); plt.close()

# 2. projection: radar points on the RGB image, coloured by depth, near vs far
fig, ax = plt.subplots(1, 2, figsize=(9, 6.2))
for a, k in zip(ax, (28, 26)):
    s, xy, z, L = load(k); img, uv = cam(k, 'g'); P = uv(xy, z)
    a.imshow(img); sc_ = a.scatter(P[:, 0], P[:, 1], c=100 * (z - np.median(z)), s=4, cmap='coolwarm', vmin=-15, vmax=15, alpha=0.9); crop(a, P)
    a.set_title(f"Set {k}: {rec[k]['dist']} m, {len(xy)} body points", fontsize=14)
cb = fig.colorbar(sc_, ax=ax, fraction=0.03, pad=0.02); cb.set_label('depth vs body median (cm)', fontsize=12)
plt.savefig(f'{OUT}/projection.png', dpi=170, facecolor='white', bbox_inches='tight'); plt.close()

# 3. automatic ground truth: phone visible in GT photo -> outline -> labelled radar points
k = 22; s, xy, z, L = load(k); img, uv = cam(k, 'g'); P = uv(xy, z)
fig, ax = plt.subplots(1, 2, figsize=(9, 6.2))
ax[0].imshow(img); hb = hull(P[L]); ax[0].plot(hb[:, 0], hb[:, 1], c='cyan', lw=2.5); crop(ax[0], P); ax[0].set_title('Ground-truth photo: labelled region', fontsize=14)
ax[1].scatter(xy[~L, 0], xy[~L, 1], c='0.7', s=4); ax[1].scatter(xy[L, 0], xy[L, 1], c='red', s=10)
ax[1].invert_yaxis(); ax[1].set_aspect('equal'); ax[1].axis('off'); ax[1].set_title('Radar points labelled "phone"', fontsize=14)
plt.tight_layout(); plt.savefig(f'{OUT}/groundtruth.png', dpi=170, facecolor='white'); plt.close()

# 4. results on the image: 2 x 3, phone outline + top-3 guesses on the ground-truth photo
fig, ax = plt.subplots(2, 3, figsize=(12, 9.2))
for a, k in zip(ax.ravel(), (22, 26, 28, 23, 27, 33)):
    s, xy, z, L = load(k); img, uv = cam(k, 'g'); G, gz, _ = guesses(k); P = uv(xy, z)
    a.imshow(img); hb = hull(P[L]); a.plot(hb[:, 0], hb[:, 1], c='cyan', lw=2.5)
    for q in (2, 1, 0):
        u = uv(G[q][None], gz[q])[0]; a.plot(*u, 'o', mfc='none', mec=COL[q], ms=[20, 14, 14][q], mew=[3.5, 2.5, 2.5][q])
    crop(a, P); r = rec[k]
    a.set_title(f"Set {k} ({r['dist']} m) - {'hit' if r['top1'] else 'top-3 hit' if r['top3'] else 'miss'}, {r['top1_cm']:.1f} cm", fontsize=14)
fig.legend(handles=[Line2D([], [], color='cyan', lw=2.5, label='true phone'), Line2D([], [], ls='none', marker='o', mfc='none', mec='lime', ms=13, mew=3, label='guess #1'),
                    Line2D([], [], ls='none', marker='o', mfc='none', mec='yellow', ms=10, mew=2.5, label='guess #2'), Line2D([], [], ls='none', marker='o', mfc='none', mec='orange', ms=10, mew=2.5, label='guess #3')],
           loc='lower center', ncol=4, frameon=False, fontsize=14)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig(f'{OUT}/results_rgb.png', dpi=150, facecolor='white'); plt.close()
print('ok')
