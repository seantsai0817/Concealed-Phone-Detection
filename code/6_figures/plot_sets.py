'''One figure per held-out set for the SELECTED configuration (selected.json), plus a gallery.
Left: ground-truth photo (phone visible) with the phone outline and the system's top-3 guesses projected onto it.
Middle: the concealed photo (what the scanner actually faces) with the same marks.
Right: radar score map (2 cm spots) with phone outline and the top-3 guesses.'''
import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull, cKDTree
import full_run as FR, sys, os
SRC = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEL = json.load(open(SRC)); cfg = json.load(open(f"results/{SEL['config']}.json"))
psets = sorted(FR.TUNE | (set(range(1, 17)) if cfg['pool'] == 'A' else set()))
model = FR.fit(cfg['method'], cfg['windows'], [s for s in FR.S if s['set'] in psets])
RGB = '/mnt/user-data/uploads/Lab/sean_phone_detection_result5/heldout_rgb'
COL = ['lime', 'yellow', 'orange']
def hull(P):
    h = ConvexHull(P); return np.vstack([P[h.vertices], P[h.vertices[:1]]])
def draw(k, axs):
    rec = [x for x in SEL['held_records'] if x['set'] == k][0]
    s = [x for x in FR.S if x['set'] == k and x['kind'] == 'c'][0]
    d = np.load(glob.glob(f"/home/claude/sys1115/heldout_17_26/run/data5_2d/{s['scene']}.npz")[0])
    xy, z, L = d['xy'], d['z'], d['label'] == 1
    sc = FR.score(model, s, cfg['windows']); t = FR.top3(s['C'], sc); G = s['C'][t]
    tree = cKDTree(xy); gz = np.array([np.median(z[tree.query_ball_point(c, 0.04)]) for c in G])
    for a, kind in zip(axs[:2], ('g', 'c')):
        g = np.load(f'{RGB}/{kind}{k}.npz'); fx, fy, cx, cy = (float(g[q]) for q in ('fx', 'fy', 'ppx', 'ppy'))
        uv = lambda P, Z: np.c_[fx * P[:, 0] / Z + cx, fy * P[:, 1] / Z + cy]
        body = uv(xy, z); a.imshow(g['img'])
        ph = uv(xy[L], z[L]); hb = hull(ph); a.plot(hb[:, 0], hb[:, 1], c='cyan', lw=2.2)
        for q, (p, zz) in enumerate(zip(G, gz)):
            u = uv(p[None], zz)[0]; a.plot(*u, 'o', mfc='none', mec=COL[q], ms=[22, 16, 16][q], mew=[3, 2, 2][q])
        lo, hi = body.min(0), body.max(0); m = 0.08 * (hi - lo).max()
        a.set_xlim(lo[0] - m, hi[0] + m); a.set_ylim(hi[1] + m, lo[1] - m); a.axis('off')
    axs[0].set_title('ground-truth photo (phone visible)', fontsize=11); axs[1].set_title('concealed photo (what is scanned)', fontsize=11)
    a = axs[2]; C = s['C']
    a.scatter(xy[:, 0], xy[:, 1], c='0.85', s=4)
    lo, hi = np.percentile(sc, [50, 99.7]); a.scatter(C[:, 0], C[:, 1], c=sc, s=12, cmap='magma', vmin=lo, vmax=hi, marker='s')
    hb = hull(xy[L]); a.plot(hb[:, 0], hb[:, 1], c='cyan', lw=2.2)
    for q, p in enumerate(G): a.plot(*p, 'o', mfc='none', mec=COL[q], ms=[18, 13, 13][q], mew=[3, 2, 2][q])
    a.invert_yaxis(); a.set_aspect('equal'); a.axis('off'); a.set_title('radar score map', fontsize=11)
    res = 'top-1 HIT' if rec['top1'] else ('top-3 hit' if rec['top3'] else 'miss')
    T = SEL['T'][str(k)]; det = 'detected' if (rec['top1'] and rec['top'] >= T) else 'below threshold' if rec['top1'] else ''
    return f"Set {k} | {rec['dist']} m | phone under {rec['under']} | {res}, top-1 guess {rec['top1_cm']:.1f} cm from phone outline" + (f" | {det}" if det else '')
LEG = [Line2D([], [], color='cyan', lw=2.2, label='true phone outline'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='lime', ms=13, mew=3, label='estimate #1 (top-1)'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='yellow', ms=10, mew=2, label='estimate #2'),
       Line2D([], [], ls='none', marker='o', mfc='none', mec='orange', ms=10, mew=2, label='estimate #3')]
held = sorted(FR.HELD)
LABEL = 'selected by tuning' if 'selected' in SRC else 'frozen system, fixed before the split'
for k in held:
    fig, axs = plt.subplots(1, 3, figsize=(15, 7.2)); title = draw(k, axs)
    fig.suptitle(f'{LABEL}  -  ' + title, fontsize=12); fig.legend(handles=LEG, loc='lower center', ncol=4, frameon=False, fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 0.94)); plt.savefig(f'{OUT}/set{k}.png', dpi=110, facecolor='white'); plt.close()
fig, ax = plt.subplots(3, 9, figsize=(34, 17))
for j, k in enumerate(held):
    title = draw(k, ax[:, j]); p = title.split(' | '); ax[0, j].set_title(f"{p[0]} | {p[1]} | {p[2].replace('phone under ','')}\n{p[3].split(',')[0]}, {p[3].split('guess ')[1].split(' from')[0]} off", fontsize=13)
fig.legend(handles=LEG, loc='lower center', ncol=4, frameon=False, fontsize=14)
h = SEL['held']
fig.suptitle(f"Full run, held-out sets ({LABEL}: {SEL['config']}, {SEL['threshold_rule']} threshold) - top-1 {h['top1']}/9, top-3 {h['top3']}/9 | rows: ground-truth photo, concealed photo, radar score map", fontsize=16)
plt.tight_layout(rect=(0, 0.04, 1, 0.96)); plt.savefig(f'{OUT}/gallery_heldout.png', dpi=80, facecolor='white')
print('ok')
