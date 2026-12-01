'''
Full run (2026-11-25).  Split: split.json (fixed by rule before any result).
Every combination is TUNED ONLY on the tuning pool, by leave-one-set-out inside the pool; the held-out half is touched once at the end.
Combinations:
  pool    : A = sets 1-16 + tuning half of 17-35,  B = tuning half of 17-35 only (white T-shirt data)
  windows : base3 (8x16,16x8,10x10) | tilt (+4 tilted 8x16) | big (+12x20,20x12) | all 9     [LightGBM methods: base3, all]
  method  : M0 frozen 4 features equal weights | M1 logistic 4 | M2 logistic 30 | M3 LightGBM 30 | M4 integer weight search 4
            | M5 greedy feature selection (<=6, equal weight +/-) | M6 LightGBM ranker 30
  threshold rule (detection): global = 90th percentile of out-of-fold empty-scan top scores of the tuning-half sets;
                              per-distance = the same, separately for far (>=3.2 m) and near tuning sets
Selection (uses only out-of-fold results of the tuning-half sets): top-1, then top-3, then mean reciprocal rank of the phone.
Outputs: results/<config>.json  (out-of-fold records of the pool + held-out records), then select.py picks.
'''
import json, os, sys, pickle, itertools, numpy as np, warnings
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
warnings.filterwarnings('ignore')
D = pickle.load(open('dataset9.pkl', 'rb')); S = D['scans']; NAMES = D['names']
SPLIT = json.load(open('split.json')); TUNE = set(SPLIT['tune']); HELD = set(SPLIT['held_out'])
F4 = [NAMES.index(n) for n in ('local_gain', 'abs_pm', 'ring_contrast_pm', 'edge_cm')]
WIN = {'base3': [0, 1, 2], 'tilt': [0, 1, 2, 3, 4, 5, 6], 'big': [0, 1, 2, 7, 8], 'all': list(range(9))}
_cache = {}
def Z(s, wins):
    key = (s['scene'], wins)
    if key not in _cache:
        X = s['Z'][:, WIN[wins]].astype(float); mu = np.nanmedian(X.reshape(-1, X.shape[2]), 0); sd = np.nanstd(X.reshape(-1, X.shape[2]), 0) + 1e-9
        _cache[key] = np.nan_to_num((X - mu) / sd, nan=-3.0).astype(np.float32)
    return _cache[key]
def top3(C, sc):
    o = np.argsort(-sc); t = []
    for i in o:
        if all(np.linalg.norm(C[i] - C[j]) > 0.10 for j in t): t.append(i)
        if len(t) == 3: break
    return t
def rows(scans, cols, wins):
    nw = len(WIN[wins]); X = np.concatenate([Z(s, wins)[:, :, cols].reshape(-1, len(cols)) for s in scans])
    y = np.concatenate([np.repeat(s['y'], nw) for s in scans]); return X, y
def objective(scans, w, cols, wins):
    v = []
    for s in [x for x in scans if x['kind'] == 'c']:
        sc = (Z(s, wins)[:, :, cols] * w).sum(2).max(1); t = top3(s['C'], sc)
        r = int((sc[s['y'] == 0] >= sc[s['y'] == 1].max()).sum())
        v.append((s['fp'][t[0]] <= 3) + 0.1 * any(s['fp'][i] <= 3 for i in t) + 0.01 / (1 + r))
    return np.mean(v)
def fit(method, wins, train):
    if method == 'M0': return ('lin', F4, np.ones(4))
    if method == 'M4':
        best = max((objective(train, np.array(w, float), F4, wins), w) for w in itertools.product(range(4), repeat=4) if sum(w) > 0)
        return ('lin', F4, np.array(best[1], float))
    if method == 'M5':
        cols, w, cur = [], [], -1
        while len(cols) < 6:
            o, j, sg = max((objective(train, np.array(w + [sg], float), cols + [j], wins), j, sg) for j in range(len(NAMES)) if j not in cols for sg in (1, -1))
            if o <= cur + 1e-9: break
            cols.append(j); w.append(sg); cur = o
        return ('lin', cols, np.array(w, float))
    cols = F4 if method == 'M1' else list(range(len(NAMES)))
    if method == 'M6':
        c = [s for s in train if s['kind'] == 'c']   # one ranking group per (scan, window shape): keeps each group under LightGBM's 10000-row limit
        X = np.concatenate([Z(s, wins)[:, w][:, cols] for s in c for w in range(len(WIN[wins]))]); y = np.concatenate([s['y'] for s in c for w in range(len(WIN[wins]))])
        m = lgb.LGBMRanker(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=2)
        m.fit(X, y, group=[len(s['C']) for s in c for w in range(len(WIN[wins]))]); return ('mdl', cols, m)
    X, y = rows(train, cols, wins)
    if method in ('M1', 'M2'):
        m = LogisticRegression(C=1.0 if method == 'M1' else 0.1, class_weight='balanced', max_iter=2000); m.fit(X, y); return ('mdl', cols, m)
    m = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1), verbose=-1, random_state=0, n_jobs=2)
    m.fit(X, y); return ('mdl', cols, m)
def score(model, s, wins):
    kind, cols, m = model; Zs = Z(s, wins)
    if kind == 'lin': return (Zs[:, :, cols] * m).sum(2).max(1)
    X = Zs[:, :, cols].reshape(-1, len(cols))
    v = m.decision_function(X) if hasattr(m, 'decision_function') else (m.predict(X) if isinstance(m, lgb.LGBMRanker) else m.predict(X, raw_score=True))
    return v.reshape(-1, len(WIN[wins])).max(1)
def evaluate(model, sets, wins):
    out = []
    for k in sets:
        c = [s for s in S if s['set'] == k and s['kind'] == 'c'][0]; n = [s for s in S if s['set'] == k and s['kind'] == 'n'][0]
        sc = score(model, c, wins); t = top3(c['C'], sc); sn = score(model, n, wins); tn = top3(n['C'], sn)
        r = int((sc[c['y'] == 0] >= sc[c['y'] == 1].max()).sum())
        out.append(dict(set=k, dist=c['dist'], under=c['under'], top1=bool(c['fp'][t[0]] <= 3), top3=bool(any(c['fp'][i] <= 3 for i in t)),
                        top1_cm=float(c['fp'][t[0]]), guesses=[c['C'][i].tolist() for i in t], rank=r, lucky=bool(n['fp'][tn[0]] <= 3),
                        top=float(sc.max()), empty_top=float(sn.max()), chance=float(c['y'].mean())))
    return out
def run(pool, method, wins):
    name = f'{pool}_{method}_{wins}'; path = f'results/{name}.json'
    if os.path.exists(path): return
    psets = sorted(TUNE | (set(range(1, 17)) if pool == 'A' else set()))
    oof = []
    for k in psets:                                    # leave-one-set-out inside the tuning pool
        train = [s for s in S if s['set'] in psets and s['set'] != k]
        oof += evaluate(fit(method, wins, train), [k], wins)
    final = fit(method, wins, [s for s in S if s['set'] in psets])
    held = evaluate(final, sorted(HELD), wins)          # stored; only select.py decides which config is reported
    extra = {}
    if final[0] == 'lin': extra = dict(features=[NAMES[j] for j in final[1]], weights=final[2].tolist())
    json.dump(dict(config=name, pool=pool, method=method, windows=wins, oof=oof, held=held, **extra), open(path, 'w'))
    print('done', name, flush=True)
if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    cfgs = [(p, m, w) for p in ('A', 'B') for m in ('M0', 'M1', 'M2', 'M4', 'M5', 'M3', 'M6') for w in WIN
            if not (m in ('M3', 'M6') and w in ('tilt', 'big'))]
    for c in cfgs: run(*c)
    print('ALL DONE', flush=True)
