# Held-out test, sets 17-26: run the FROZEN system once (frozen_config.json) and score it. No setting is changed here.
import json, glob, numpy as np
from system_score import system, top3
CFG = json.load(open('../frozen_config.json')); T = CFG['system']['threshold_for_detection']
TROUSERS = set(CFG['data']['report_separately']['phone_under_trousers'])
scenes = {int(f.split('_c')[-1][:-4]): f.split('/')[-1][:-4] for f in glob.glob('data5_2d/[0-9]*m_c*.npz')}
rows = []
for k in sorted(scenes):
    c = scenes[k]; n = c.replace('_c', '_n')
    d = np.load(f'data5_2d/{c}.npz'); P = d['xy'][d['label'] == 1]
    C, sc = system(c); t = top3(C, sc)
    fp = np.array([100 * np.min(np.linalg.norm(P - x, axis=1)) for x in C])
    ph = fp <= 3; best = sc[ph].max() if ph.any() else -np.inf
    rank = int((sc[~ph] >= best).sum())
    Cn, sn = system(n)
    inc = d['inc'][d['label'] == 1]
    rows.append(dict(set=k, scene=c, under='trousers' if k in TROUSERS else 'T-shirt', phone_pts=int(len(P)),
                     top1=bool(fp[t[0]] <= 3), top3=bool(any(fp[i] <= 3 for i in t)), top1_cm=round(float(fp[t[0]]), 1),
                     phone_rank=rank, spots=int(len(C)), chance=round(float(ph.mean()), 3),
                     top_score=round(float(sc.max()), 2), nophone_top_score=round(float(sn.max()), 2),
                     detected=bool(sc.max() >= T and fp[t[0]] <= 3), false_alarm=bool(sn.max() >= T),
                     phone_median_incidence_deg=round(float(np.median(inc)), 1)))
for r in rows:
    print(f"set {r['set']} ({r['under']:8s}) top1 {'HIT ' if r['top1'] else 'miss'} ({r['top1_cm']:5.1f} cm)  top3 {'hit' if r['top3'] else '-  '}  "
          f"rank {r['phone_rank']:3d}/{r['spots']}  chance {r['chance']:.3f}  score {r['top_score']:5.1f}  empty {r['nophone_top_score']:5.1f}  "
          f"det {'Y' if r['detected'] else '-'}  FA {'Y' if r['false_alarm'] else '-'}  phone inc {r['phone_median_incidence_deg']:.0f} deg")
for grp, sel in (('T-shirt sets', lambda r: r['under'] == 'T-shirt'), ('trousers sets', lambda r: r['under'] == 'trousers'), ('all 10', lambda r: True)):
    R = [r for r in rows if sel(r)]
    print(f"{grp:13s}: top-1 {sum(r['top1'] for r in R)}/{len(R)}, top-3 {sum(r['top3'] for r in R)}/{len(R)}, "
          f"detected (score>={T}) {sum(r['detected'] for r in R)}/{len(R)}, false alarms {sum(r['false_alarm'] for r in R)}/{len(R)}, "
          f"chance top-1 ~{np.mean([r['chance'] for r in R]):.3f}")
json.dump(rows, open('../heldout_results.json', 'w'), indent=1)
