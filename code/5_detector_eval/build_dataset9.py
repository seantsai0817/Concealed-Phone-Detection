'''  (full_run copy: all 9 window shapes kept, distance per scan added; otherwise identical to optimize_all/build_dataset.py)
Pooled spot dataset, sets 1-35 (concealed + no-phone).  Nothing is fitted here.
Per scan: the 2 cm spots and their 30 features for the 3 base windows (8x16, 16x8, 10x10 cm), head/neck + lower legs skipped
(the same spots the frozen system scores).  Each feature is z-scored within the scan (median, std over spot x window), NaN -> -3,
exactly as the frozen system does.  Reflection-pattern features come from the garment's own pattern (light grey for 1-16, white for 17-35).
Label: spot centre within 3 cm of the phone outline (nearest labelled phone radar point) = 1; every no-phone spot = 0.
Sessions: S1 = sets 1-10 (Nov 10, light grey, 2.5 m), S2 = 11-16 (Nov 11, light grey, 3.0 m),
          S3 = 17-26 (Nov 21, white, 3.5-4.8 m), S4 = 27-35 (Nov 22, white, 2.5-2.9 m).
'''
import glob, numpy as np, pickle
OLD = '/home/claude/sys1115/pointnet_phone_v4/data4_2d'; NEW = '/home/claude/sys1115/heldout_17_26/run/data5_2d'
TROUSERS = {20, 23, 24, 27, 35}
def scene(k, t):
    if k <= 16: return OLD, f'2.5m_{t}{k:02d}'
    return NEW, [f.split('/')[-1][:-4] for f in glob.glob(f'{NEW}/[0-9]*m_{t}{k}.npz')][0]
def session(k): return 1 if k <= 10 else 2 if k <= 16 else 3 if k <= 26 else 4
scans = []
for k in range(1, 36):
    Dc, sc = scene(k, 'c'); d = np.load(f'{Dc}/{sc}.npz'); P = d['xy'][d['label'] == 1]
    for t in 'cn':
        D, s = scene(k, t); f = np.load(f'{D}/feat_v3_{s}.npz'); names = [str(x) for x in f['names']]
        keep = ~f['skip']; X = f['F'][keep].astype(float)          # [spots, 9 windows, 30]
        Z = X   # raw features; z-scored later within the scan over the window set in use (as the frozen system does over its 3 windows)
        C = f['C'][keep]; fp = np.array([100 * np.min(np.linalg.norm(P - c, axis=1)) for c in C])   # cm to the phone outline (also used for empty scans: where the phone WOULD be)
        dist = 2.5 if k <= 10 else (3.0 if k <= 16 else float(s.split('m_')[0]))
        scans.append(dict(set=k, kind=t, scene=s, dist=dist, session=session(k), under='trousers' if k in TROUSERS else 'T-shirt',
                          Z=Z.astype(np.float32), C=C, fp=fp, y=(fp <= 3).astype(np.int8) if t == 'c' else np.zeros(len(C), np.int8)))
pickle.dump(dict(scans=scans, names=names), open('/home/claude/sys1115/full_run/dataset9.pkl', 'wb'))
for S in (1, 2, 3, 4):
    c = [s for s in scans if s['session'] == S and s['kind'] == 'c']
    print(f'session S{S}: {len(c)} phone scans, spots/scan {np.mean([len(s["C"]) for s in c]):.0f}, phone spots/scan {np.mean([s["y"].sum() for s in c]):.0f}, chance top-1 {np.mean([s["y"].mean() for s in c]):.3f}')
print('features:', names)
