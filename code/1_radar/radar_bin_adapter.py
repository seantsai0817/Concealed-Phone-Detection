'''
Adapter: Mustang radar raw .bin (or a lossless .npz cache of it) -> the arrays
that preprocess_radar_data_v2.py needs, without going through MATLAB.

Python port of the loading part of single_scan.m:
  - reads the 4 raster passes from the .bin (int16 IF samples)
  - drops the guard band + initial discard samples   -> Nf = 875 freq samples
  - flips the odd passes (1,3) along elevation so all 4 share one grid
  - builds the range axis, the positioner az/el vectors (deg) and the
    beam-steered az/el grids (rad, ACTI_Beam_Steer_JR_Sean, vectorized)

Nothing is windowed or averaged here. The passes are combined only when the
caller asks for it (see combine_scans), so a cache keeps all the information
in the .bin.

Combine modes:
  mean4          coherent average of all 4 passes (what single_scan.m / v1 use)
  scan1..scan4   one pass
  pair13, pair24 coherent average of the two passes in one raster direction
  power4         handled by the caller: range-compress each pass, average |.|^2

Cache (.npz, uncompressed): scans int16 [4,Nf,Na,Ne] (odd passes already
flipped), range_bins, az/el vectors, az/el grids, and every acquisition
parameter. ~400 MB for a full capture.
'''

import os
import numpy as np


COMBINE_MODES = ("mean4", "scan1", "scan2", "scan3", "scan4", "pair13", "pair24", "power4")

# acquisition parameters, copied from single_scan.m
PARAMS = dict(
    num_samples=1024,                   # frequency points per sweep
    guard_band=4,                       # guard samples per sweep
    SPEED_OF_LIGHT=299698652.321823,    # m/s
    bandwidth=550e6,                    # Hz
    discard_ind=150,                    # initial sample discard
    fft_padding_factor=4,
    height_above_ground=1.5,            # m
    feed_xyz=(0.0, 12.0, 0.0),          # ACTI_Beam_Steer_JR_Sean feed position
    offset_xyz=(0.0, 0.0, 0.0),
    scan_rows=((26, 106), (120, 200), (210, 290), (304, 384)),  # pass boundaries, in az lines
)


def _derived(param):
    el_deg_val = np.arange(80) * -0.25 + 10.0 + 45.0       # (10.0:-0.25:-9.75) + 45
    az_deg_val = np.arange(720) * -0.25 + 60.0             # 60:-0.25:(-120+0.25)
    pulses_per_scan = az_deg_val.size
    fftSize = param["num_samples"] * param["fft_padding_factor"]
    samples_per_sweep = param["num_samples"] + param["guard_band"]
    return el_deg_val, az_deg_val, pulses_per_scan, fftSize, samples_per_sweep


def beam_steer(alpha_deg, beta_deg, feed_xyz, offset_xyz=(0.0, 0.0, 0.0)):
    '''
    Vectorized ACTI_Beam_Steer_JR_Sean.m.
    alpha_deg: elevation positioner angles [nalpha], beta_deg: azimuth [nbeta]
    returns az, el in radians, shape [nalpha, nbeta] (same as the MATLAB function)
    '''
    alpha = np.deg2rad(np.asarray(alpha_deg, dtype=float))[:, None]   # [nalpha,1]
    beta = np.deg2rad(np.asarray(beta_deg, dtype=float))[None, :]     # [1,nbeta]
    feed = np.asarray(feed_xyz, dtype=float)
    offset = np.asarray(offset_xyz, dtype=float)

    # mirror normal for every (alpha, beta)
    n = np.stack(np.broadcast_arrays(np.cos(alpha) * np.cos(beta),
                                     np.sin(alpha) * np.cos(beta),
                                     -np.sin(beta) + 0 * alpha), axis=-1)   # [nalpha,nbeta,3]

    if np.sum(offset) == 0.0:
        r_inc = np.broadcast_to(feed / np.linalg.norm(feed), n.shape)
    else:
        ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
        ca, sa, cb, sb = np.broadcast_arrays(ca, sa, cb, sb)
        rmat = np.stack([
            np.stack([ca * cb, -sa, ca * sb], axis=-1),
            np.stack([sa * cb, ca, sa * sb], axis=-1),
            np.stack([-sb, np.zeros_like(sb), cb], axis=-1),
        ], axis=-2)                                                   # [nalpha,nbeta,3,3]
        r_inc = feed - rmat @ offset
        r_inc = r_inc / np.linalg.norm(r_inc, axis=-1, keepdims=True)

    # reflection: (2 n n^T - I) r_inc = 2 (n . r_inc) n - r_inc
    r_ref = 2.0 * np.sum(n * r_inc, axis=-1, keepdims=True) * n - r_inc

    az = -np.arcsin(r_ref[..., 2])
    el = -np.arctan2(r_ref[..., 1], r_ref[..., 0])
    return az, el


def read_bin(bin_path, param=PARAMS):
    '''
    Read the 4 raster passes and the scan geometry from a raw .bin.
    returns a dict (see module docstring); scans is int16 [4,Nf,Na,Ne]
    '''
    el_deg_val, az_deg_val, pulses_per_scan, fftSize, samples_per_sweep = _derived(param)

    needed = param["scan_rows"][-1][1] * pulses_per_scan * samples_per_sweep * 2
    fsize = os.path.getsize(bin_path)
    if fsize < needed:
        raise ValueError(f"{bin_path}: {fsize} bytes, need at least {needed} for 4 passes "
                         "(Git LFS pointer or a short capture?)")

    raw_all = np.memmap(bin_path, dtype="<i2", mode="r")
    start = param["guard_band"] + param["discard_ind"] - 1   # MATLAB (guard+discard):end, 0-indexed

    scans = []
    for (row_min, row_max) in param["scan_rows"]:
        pulse_min = row_min * pulses_per_scan          # 1-indexed pulse number (MATLAB)
        pulse_max = row_max * pulses_per_scan - 1
        i0 = (pulse_min - 1) * samples_per_sweep
        i1 = pulse_max * samples_per_sweep
        raw = np.asarray(raw_all[i0:i1]).reshape(samples_per_sweep, -1, order="F")
        initial = raw[start:, :]                                       # [Nf, pulses]
        scans.append(initial.reshape(initial.shape[0], pulses_per_scan, -1, order="F"))
    del raw_all

    # odd passes run elevation the other way -> flip them onto the even-pass grid
    scans[0] = scans[0][:, :, ::-1]
    scans[2] = scans[2][:, :, ::-1]
    scans = np.ascontiguousarray(np.stack(scans, axis=0))              # [4,Nf,Na,Ne] int16
    Nf = scans.shape[1]

    # range axis (single_scan.m)
    range_res = param["SPEED_OF_LIGHT"] / (2 * param["bandwidth"] * Nf / param["num_samples"])
    range_bins = np.arange(fftSize // 2) * (range_res * Nf / fftSize)

    # angles: el order of the even passes (single_scan.m with scan_idx = 4)
    az_bins_raw = az_deg_val
    el_bins_raw = el_deg_val[::-1].copy()
    az, el = beam_steer(el_bins_raw, az_bins_raw, param["feed_xyz"], param["offset_xyz"])
    az_grid = az.T.copy()                                               # [Na,Ne] rad
    el_grid = el.T.copy()

    return dict(
        scans=scans, range_bins=range_bins, fftSize=fftSize,
        az_bins_raw=az_bins_raw, el_bins_raw=el_bins_raw,
        az_grid=az_grid, el_grid=el_grid,
        height_above_ground=param["height_above_ground"],
        params={k: v for k, v in param.items()},
        source_file=os.path.abspath(bin_path),
        source_size=fsize, source_mtime=os.path.getmtime(bin_path),
    )


def save_cache(cache_path, d):
    p = d["params"]
    np.savez(cache_path,
             scans=d["scans"], range_bins=d["range_bins"], fftSize=d["fftSize"],
             az_bins_raw=d["az_bins_raw"], el_bins_raw=d["el_bins_raw"],
             az_grid=d["az_grid"], el_grid=d["el_grid"],
             height_above_ground=d["height_above_ground"],
             source_file=d["source_file"], source_size=d["source_size"],
             source_mtime=d["source_mtime"],
             odd_scans_flipped=True,
             **{f"param_{k}": np.asarray(v) for k, v in p.items()})


def load_cache(cache_path):
    z = np.load(cache_path, allow_pickle=False)
    params = {k[len("param_"):]: z[k] for k in z.files if k.startswith("param_")}
    return dict(
        scans=z["scans"], range_bins=z["range_bins"], fftSize=int(z["fftSize"]),
        az_bins_raw=z["az_bins_raw"], el_bins_raw=z["el_bins_raw"],
        az_grid=z["az_grid"], el_grid=z["el_grid"],
        height_above_ground=float(z["height_above_ground"]),
        params=params, source_file=str(z["source_file"]),
        source_size=int(z["source_size"]), source_mtime=float(z["source_mtime"]),
    )


def load_radar(path, cache=None):
    '''
    path: .bin (raw capture) or .npz (cache written by this module)
    cache: optional .npz path. If it exists and was made from this .bin
           (same size and mtime) it is loaded; otherwise the .bin is read and
           the cache is written.
    '''
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return load_cache(path)
    if ext != ".bin":
        raise ValueError(f"radar_bin_adapter handles .bin / .npz, got {path}")

    if cache and os.path.exists(cache):
        d = load_cache(cache)
        if (d["source_size"] == os.path.getsize(path)
                and d["source_mtime"] == os.path.getmtime(path)):
            print(f"Loaded cache {cache}")
            return d
        print(f"Cache {cache} is from a different/changed .bin, rebuilding")

    d = read_bin(path)
    if cache:
        save_cache(cache, d)
        print(f"Wrote cache {cache}")
    return d


def combine_scans(scans, mode):
    '''
    scans: [4,Nf,Na,Ne] (odd passes flipped). returns float64 [Nf,Na,Ne].
    power4 is not a sample-domain combination; the caller handles it.
    '''
    s = lambda i: scans[i].astype(np.float64)
    if mode == "mean4":
        return 0.25 * (s(0) + s(1) + s(2) + s(3))
    if mode in ("scan1", "scan2", "scan3", "scan4"):
        return s(int(mode[-1]) - 1)
    if mode == "pair13":
        return 0.5 * (s(0) + s(2))
    if mode == "pair24":
        return 0.5 * (s(1) + s(3))
    raise ValueError(f"combine mode '{mode}' has no single data_if; use one of {COMBINE_MODES}")
