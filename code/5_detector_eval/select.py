'''Pick ONE configuration using only the out-of-fold results of the tuning-half sets (17-35 tuning half), then report its held-out score.
Order: top-1, top-3, mean 1/(1+rank); remaining ties -> simpler model (fixed order below).
Threshold rule (global vs per-distance) picked the same way: by out-of-fold detection rate on the tuning half.
All other configurations' held-out scores are listed afterwards, marked NOT USED FOR SELECTION.'''
import json, glob, numpy as np
SPLIT = json.load(open('split.json')); TUNE = set(SPLIT['tune'])
ORDER = ['M0', 'M4', 'M5', 'M1', 'M2', 'M3', 'M6']; WORD = ['base3', 'big', 'tilt', 'all']
R = [json.load(open(f)) for f in sorted(glob.glob('results/*.json'))]
far = lambda d: d >= 3.2
def thresholds(r, rule):
    t = [x for x in r['oof'] if x['set'] in TUNE]
    if rule == 'global': T = np.percentile([x['empty_top'] for x in t], 90); return lambda d: T
    Tf = np.percentile([x['empty_top'] for x in t if far(x['dist'])], 90); Tn = np.percentile([x['empty_top'] for x in t if not far(x['dist'])], 90)
    return lambda d: Tf if far(d) else Tn
def summary(recs, T):
    n = len(recs)
    return dict(n=n, top1=sum(x['top1'] for x in recs), top3=sum(x['top3'] for x in recs), lucky=sum(x['top1'] and x['lucky'] for x in recs),
                det=sum(x['top1'] and x['top'] >= T(x['dist']) for x in recs), fa=sum(x['empty_top'] >= T(x['dist']) for x in recs),
                mrr=float(np.mean([1 / (1 + x['rank']) for x in recs])))
rows = []
for r in R:
    tt = [x for x in r['oof'] if x['set'] in TUNE]
    for rule in ('global', 'per_distance'):
        T = thresholds(r, rule); s = summary(tt, T)
        key = (s['top1'], s['top3'], round(s['mrr'], 4), s['det'] - s['fa'], -ORDER.index(r['method']), -WORD.index(r['windows']), r['pool'] == 'A')
        rows.append((key, r, rule, s, summary(r['held'], T)))
rows.sort(key=lambda z: z[0], reverse=True)
best = rows[0]; _, r, rule, s, h = best
out = []
p = lambda *a: out.append(' '.join(str(x) for x in a))
p('FULL RUN  -  selection used ONLY the tuning-half sets', sorted(TUNE), '(out-of-fold, leave-one-set-out inside the pool)')
p(f"SELECTED: pool {r['pool']} ({'sets 1-16 + tuning half' if r['pool']=='A' else 'tuning half only'}), method {r['method']}, windows {r['windows']}, threshold {rule}")
if 'features' in r: p('  features/weights:', list(zip(r['features'], r['weights'])))
p(f"  tuning half (out-of-fold, 10 sets): top-1 {s['top1']}/10, top-3 {s['top3']}/10, detection {s['det']}/10, false alarms {s['fa']}/10")
p(f"  HELD-OUT (9 sets, scored once):     top-1 {h['top1']}/9, top-3 {h['top3']}/9, top-1 hits also hit on the empty body {h['lucky']}, detection {h['det']}/9, false alarms {h['fa']}/9")
p('  per held-out set:')
T = thresholds(r, rule)
for x in r['held']:
    p(f"    set {x['set']} {x['dist']} m {x['under']:8s}  top-1 {'HIT ' if x['top1'] else 'miss'} ({x['top1_cm']:.1f} cm from phone)  top-3 {'HIT' if x['top3'] else 'miss'}  rank {x['rank']}  score {x['top']:.2f}  empty {x['empty_top']:.2f}  T {T(x['dist']):.2f}  lucky {x['lucky']}")
p('\nALL configurations (sorted by the selection key; HELD-OUT columns are NOT used for selection):')
p(f"{'config':22s} {'thr':12s} | tune t1 t3  det fa | HELD t1 t3 det fa")
for _, r2, rule2, s2, h2 in rows:
    p(f"{r2['config']:22s} {rule2:12s} |      {s2['top1']:2d} {s2['top3']:2d}  {s2['det']:2d}  {s2['fa']:2d} |      {h2['top1']}  {h2['top3']}  {h2['det']}  {h2['fa']}")
open('full_run_results.txt', 'w').write('\n'.join(out)); print('\n'.join(out[:20]))
json.dump(dict(config=r['config'], threshold_rule=rule, tune=s, held=h, held_records=r['held'],
               T={str(x['set']): float(T(x['dist'])) for x in r['held']}), open('selected.json', 'w'), indent=1, default=lambda o: o.item())

# Reference (not a selection): the frozen system, fixed on sets 1-16 before this split existed (equal weights, base3, no fitting)
for _, r2, rule2, s2, h2 in rows:
    if r2['config'] == 'A_M0_base3' and rule2 == rule:
        T2 = thresholds(r2, rule2)
        json.dump(dict(config=r2['config'], threshold_rule=rule2, tune=s2, held=h2, held_records=r2['held'],
                       T={str(x['set']): float(T2(x['dist'])) for x in r2['held']}), open('frozen_reference.json', 'w'), indent=1, default=lambda o: o.item())
        print('\nFROZEN reference A_M0_base3:', 'tune', s2, '\nheld', h2)
        for x in r2['held']: print(x['set'], x['top1'], x['top3'], round(x['top1_cm'],1), x['rank'], 'lucky', x['lucky'])
