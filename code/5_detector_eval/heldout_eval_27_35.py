# Held-out test, sets 27-35: frozen system (frozen_config.json) + addendum thresholds (frozen_config_addendum_27_35.json).
# Run once; nothing is changed after seeing the output. Includes the lucky-hit check against the empty body of the same pose.
import json, glob, numpy as np
from system_score import system, top3
ADD = json.load(open('../frozen_config_addendum_27_35.json'))
T1 = ADD['thresholds_reported']['T1']['value']; T2 = ADD['thresholds_reported']['T2']['value']
TROUSERS = set(ADD['data']['phone_under_trousers_report_separately'])
scenes = {}
for f in glob.glob('data5_2d/[0-9]*m_c*.npz'):
    k = int(f.split('_c')[-1][:-4])
    if 27 <= k <= 35: scenes[k] = f.split('/')[-1][:-4]
rows = []
for k in sorted(scenes):
    c = scenes[k]; n = c.replace('_c', '_n'); d = np.load(f'data5_2d/{c}.npz'); P = d['xy'][d['label'] == 1]
    C, sc = system(c); t = top3(C, sc); fp = np.array([100 * np.min(np.linalg.norm(P - x, axis=1)) for x in C]); ph = fp <= 3
    rank = int((sc[~ph] >= sc[ph].max()).sum())
    Cn, sn = system(n); tn = top3(Cn, sn); fpn = np.array([100 * np.min(np.linalg.norm(P - x, axis=1)) for x in Cn])
    rows.append(dict(set=k, scene=c, under='trousers' if k in TROUSERS else 'T-shirt', top1=bool(fp[t[0]] <= 3), top3=bool(any(fp[i] <= 3 for i in t)),
                     top1_cm=round(float(fp[t[0]]), 1), phone_rank=rank, spots=int(len(C)), chance=round(float(ph.mean()), 3),
                     top_score=round(float(sc.max()), 2), nophone_top_score=round(float(sn.max()), 2),
                     empty_top_guess_cm=round(float(fpn[tn[0]]), 1), phone_spot_with=round(float(sc[ph].max()), 2),
                     phone_spot_empty=round(float(sn[fpn <= 3].max()), 2) if (fpn <= 3).any() else None,
                     det_T1=bool(sc.max() >= T1 and fp[t[0]] <= 3), fa_T1=bool(sn.max() >= T1),
                     det_T2=bool(sc.max() >= T2 and fp[t[0]] <= 3), fa_T2=bool(sn.max() >= T2)))
for r in rows:
    lucky = r['empty_top_guess_cm'] <= 3
    print(f"set {r['set']} ({r['under']:8s}) top1 {'HIT ' if r['top1'] else 'miss'} ({r['top1_cm']:5.1f} cm) top3 {'hit' if r['top3'] else '-  '} rank {r['phone_rank']:3d}/{r['spots']} "
          f"| phone spot {r['phone_spot_with']:5.1f} vs empty {r['phone_spot_empty']:5.1f} ({r['phone_spot_with'] - r['phone_spot_empty']:+.1f}) {'LUCKY? empty body tops there' if lucky else ''}"
          f"| score {r['top_score']:5.1f} empty {r['nophone_top_score']:5.1f} | T1 det {'Y' if r['det_T1'] else '-'} FA {'Y' if r['fa_T1'] else '-'} | T2 det {'Y' if r['det_T2'] else '-'} FA {'Y' if r['fa_T2'] else '-'}")
for grp, sel in (('T-shirt sets', lambda r: r['under'] == 'T-shirt'), ('trousers sets', lambda r: r['under'] == 'trousers'), ('all 9', lambda r: True)):
    R = [r for r in rows if sel(r)]
    print(f"{grp:13s}: top-1 {sum(r['top1'] for r in R)}/{len(R)}, top-3 {sum(r['top3'] for r in R)}/{len(R)}, chance ~{np.mean([r['chance'] for r in R]):.3f} | "
          f"T1={T1}: detected {sum(r['det_T1'] for r in R)}, false alarms {sum(r['fa_T1'] for r in R)}/{len(R)} | T2={T2}: detected {sum(r['det_T2'] for r in R)}, false alarms {sum(r['fa_T2'] for r in R)}/{len(R)}")
json.dump(rows, open('../heldout_results_27_35.json', 'w'), indent=1)
