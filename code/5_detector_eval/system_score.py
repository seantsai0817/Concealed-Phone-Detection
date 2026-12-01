# Frozen system score (identical rule to the slide figures for sets 1-16): 4 features, equal weights, base-3 windows,
# z-scored within the scan, best window per 2 cm spot, head/neck + lower legs skipped.
import numpy as np
FS = ['local_gain', 'abs_pm', 'ring_contrast_pm', 'edge_cm']

def system(scene, data='data5_2d'):
    f = np.load(f'{data}/feat_v3_{scene}.npz')
    N = list(f['names']); keep = ~f['skip']
    X = f['F'][keep][:, [0, 1, 2]][:, :, [N.index(n) for n in FS]].astype(float)
    mu = np.nanmedian(X.reshape(-1, 4), 0); sd = np.nanstd(X.reshape(-1, 4), 0) + 1e-9
    return f['C'][keep], np.nan_to_num((X - mu) / sd, nan=-3.0).sum(2).max(1)

def top3(C, sc):
    o = np.argsort(-sc); t = []
    for i in o:
        if all(np.linalg.norm(C[i] - C[j]) > 0.10 for j in t): t.append(i)
        if len(t) == 3: break
    return t
