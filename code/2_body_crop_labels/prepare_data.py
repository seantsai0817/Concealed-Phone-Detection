'''
Turn the processed phone-detection scenes into labeled radar point clouds for PointNet++.

Runs on the Mac (needs your Lab scripts: visualize_rgbd_radar_v1.py, phone_detection_overview.py).

For every scene folder in --result:
  1. radar points -> RGB-D color-camera frame (same calibration as your overlays)
  2. body crop: keep radar points that project onto the mannequin in the image and
     lie between --depth-front in front of and --depth-back behind the RGB-D surface
  3. phone label (scenes with a phone): find the phone in the RGB image (your find_phone).
     --label-shape outline (default): the phone's own dark-pixel shape in the image, grown by
       --margin; a radar point is phone if it lands inside that shape AND lies within
       --phone-front / --phone-back of the phone surface. Follows tilted phones closely.
     --label-shape box: the older axis-aligned rectangle around the phone (bigger for tilted phones).
  Background cleanup (before labeling): drop points lower than --min-height above the floor
     and farther than --max-lateral left/right of the body centre (wall/floor leak at 3.5 m).
Outputs into --out:
  scenes/<scene>.npz        xyz [m, color-camera frame: x right, y down, z forward],
                            db [radar power, dB], label [0 = body, 1 = phone], meta
  label_check/<scene>.png   check these: red = labeled phone, gray = body crop
  summary.csv               one row per scene

Example (from /Users/sean/Lab/pointnet_phone):
  ../.venv/bin/python prepare_data.py --result ../sean_phone_detection_result --out data
'''

import argparse
import csv
import json
import os
import re
import sys
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
sys.path.insert(0, LAB)
from visualize_rgbd_radar_v1 import load, apply_T, project_to_color, color_depth_buffer, correct_radar  # noqa: E402
from phone_detection_overview import find_phone, body_depth  # noqa: E402


def phone_blob(rgbd, zbuf):
    '''the same dark blob your find_phone picks, returned as a pixel mask'''
    img = rgbd["reflectivity_image"].astype(float) / 255
    H, W = img.shape[:2]
    body_z = body_depth(zbuf)
    dark = (img.max(-1) < 0.16) & (np.abs(zbuf - body_z) < 0.45)
    dark[:, :W // 3] = False
    dark[:, 2 * W // 3:] = False
    dark = ndimage.binary_opening(dark, iterations=1)
    lab, n = ndimage.label(dark)
    if n == 0:
        return None
    sizes = ndimage.sum(dark, lab, range(1, n + 1))
    return lab == int(np.argmax(sizes)) + 1


def _elongation(m):
    ys, xs = np.where(m)
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]))))
    return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))


def black_phone(rgbd, zbuf, bmask, core_g=0.17, grow_g=0.19, max_dz=0.25, max_chroma=0.05,
                bridge_m=0.10, low_cut=0.80, max_elong=5.0, min_frac=0.2, max_frac=2.5):
    '''
    phone finder for clothed scans (--phone-finder black). Measured on sean_phone_detection3:
      phone  brightness ~0.06-0.09, colour spread ~0.03 (black, neutral)
      jeans  brightness ~0.14,      colour spread ~0.09 (blue)   -> rejected by colour
      shadow brightness ~0.29,      colour spread ~0.02          -> rejected by brightness
    core  = brightness < core_g and colour spread < max_chroma, on the body mask
    pieces split by the blue tape are joined (vertical closing over bridge_m),
    the outline may grow into slightly brighter glare pixels (< grow_g) next to the core,
    blobs more than max_dz off the body depth (wall fittings), strips thinner than ~3 cm (edges),
    blobs in the lowest 20% of the body (feet, stand), thin stripes (elongation > 5; a phone seen edge-on at the side of the waist reaches ~4.5) and
    blobs that are not phone-sized (0.2-2.5 x a 7.5 x 15.5 cm phone) are ignored.
    Returns the pixel mask of the phone, or None when no phone is visible.
    '''
    img = rgbd["reflectivity_image"].astype(float) / 255
    fx = rgbd["color_intrinsics"]["fx"]
    bz = body_depth(zbuf)
    g = img.mean(-1)
    neutral = (img.max(-1) - img.min(-1)) < max_chroma
    on = bmask & (np.abs(zbuf - bz) < max_dz)                 # on the body surface, not the wall behind
    thin = max(1, int(0.015 * fx / bz))                        # strips narrower than ~3 cm are edges/folds
    core = ndimage.binary_opening((g < core_g) & neutral & on, iterations=1)
    glare = (g < grow_g) & neutral & on
    k = max(3, int(bridge_m * fx / bz))
    merged = ndimage.binary_closing(core, structure=np.ones((k, 5))) | core   # join halves split by tape
    merged = ndimage.binary_opening(merged, iterations=thin)                  # then drop thin strips
    lab, n = ndimage.label(merged)
    if n == 0:
        return None
    rows = np.where(bmask.any(1))[0]
    v_cut = rows.min() + low_cut * (rows.max() - rows.min())
    expected = (0.075 * fx / bz) * (0.155 * fx / bz)
    best, best_score = None, 0.0
    for j in range(1, n + 1):
        m = lab == j
        c = m & core
        a = int(c.sum())
        if a < min_frac * expected or a > max_frac * expected:
            continue
        if np.where(m)[0].mean() > v_cut or _elongation(c) > max_elong:
            continue
        score = a * (0.25 - float(g[c].mean()))          # big and dark wins
        if score > best_score:
            best, best_score = m, score
    if best is None:
        return None
    near = ndimage.binary_dilation(best, iterations=max(2, int(0.02 * fx / bz)))
    return best | (glare & near)


def body_mask(zbuf, dilate_px, side=1 / 3):
    '''mannequin pixels: within 0.3 m of the torso depth, ignoring the outer `side` of the image
    on each edge (1/3 = centre third, the first dataset), largest blob, dilated'''
    H, W = zbuf.shape
    bz = body_depth(zbuf)
    m = np.abs(zbuf - bz) < 0.3
    m[:, :int(W * side)] = False
    m[:, int(W * (1 - side)):] = False
    lab, n = ndimage.label(ndimage.binary_opening(m, iterations=2))
    k = lab[int(0.35 * H), W // 2]
    if k == 0:
        k = int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))) + 1
    return ndimage.binary_dilation(lab == k, iterations=dilate_px), bz


def parse_name(scene):
    '''2.5m_LBM -> (2.5, "LB", "M"); 3.0m_bare -> (3.0, "bare", "")'''
    m = re.match(r"([\d.]+)m_(.+)", scene)
    if not m:
        return None, scene, ""
    dist, rest = float(m.group(1)), m.group(2)
    if rest == "bare" or re.fullmatch(r"n\d+", rest):         # v4: 2.5m_nXX = no-phone scan
        return dist, "bare", ""
    if rest == "bare":
        return dist, "bare", ""
    return dist, rest[:2], rest[2:]


def main():
    p = argparse.ArgumentParser(description="label radar points for PointNet++")
    p.add_argument("--result", default=os.path.join(LAB, "sean_phone_detection_result"))
    p.add_argument("--calib", default=os.path.join(LAB, "rgbd_radar_calib_11_4_26.npy"))
    p.add_argument("--out", default=os.path.join(HERE, "data"))
    p.add_argument("--dilate-px", type=int, default=20, help="grow the image body mask (radar-camera misalignment)")
    p.add_argument("--depth-front", type=float, default=0.10, help="keep radar points up to this far in front of the RGB-D surface [m]")
    p.add_argument("--depth-back", type=float, default=0.45, help="... and up to this far behind it [m]")
    p.add_argument("--body-side", type=float, default=1 / 3,
                   help="ignore this fraction of the image on each side when finding the mannequin "
                        "(1/3 = centre third; use ~0.2 when the mannequin is off-centre)")
    p.add_argument("--manual-phones", default=None,
                   help="JSON file {scene: [x0, y0, x1, y1]} with phone boxes (colour-image pixels) for scans the finder misses")
    p.add_argument("--phone-finder", choices=("dark", "black"), default="dark",
                   help="dark = darkest blob (bare mannequin, first dataset); black = pitch-black, phone-sized blob (clothed scans)")
    p.add_argument("--label-shape", choices=("outline", "box"), default="outline",
                   help="outline = the phone's own shape in the image; box = rectangle around it")
    p.add_argument("--margin", type=float, default=0.04, help="grow the phone shape sideways/up-down by this [m]")
    p.add_argument("--phone-front", type=float, default=0.15, help="phone label: this far in front of the phone surface [m]")
    p.add_argument("--phone-back", type=float, default=0.30, help="phone label: this far behind the phone surface [m]")
    p.add_argument("--min-height", type=float, default=0.40,
                   help="drop crop points lower than this above the floor [m] (feet, stand, floor; phones sit >0.9 m); 0 = off")
    p.add_argument("--max-lateral", type=float, default=0.45,
                   help="drop crop points farther than this left/right of the body centre [m] (wall leak); 0 = off")
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()

    calib = load(args.calib)
    T_inv = np.linalg.inv(calib["T_rgbd_to_radar_raw"])
    os.makedirs(os.path.join(args.out, "scenes"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "label_check"), exist_ok=True)
    scenes = sorted(d for d in os.listdir(args.result)
                    if os.path.exists(os.path.join(args.result, d, "radar_data.npy")) and not d.startswith("background"))
    if args.only:
        scenes = [s for s in scenes if s in args.only]

    manual = {}
    if args.manual_phones:
        with open(args.manual_phones) as f:
            manual = {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    rows = []
    for s in scenes:
        rgbd = load(os.path.join(args.result, s, "rgbd_data.npy"))
        radar = load(os.path.join(args.result, s, "radar_data.npy"))
        ci = rgbd["color_intrinsics"]
        W, H = ci["width"], ci["height"]
        R, t = rgbd["depth_to_color"]["R"], rgbd["depth_to_color"]["t"]

        r_depth = apply_T(T_inv, correct_radar(calib, radar["ptc_xyz"].reshape(-1, 3)))
        db = 10 * np.log10(np.maximum(np.asarray(radar["ptc_reflect"]).ravel(), 1e-30))
        xyz = r_depth @ R.T + t                                    # color-camera frame
        zbuf = color_depth_buffer(rgbd)
        bmask, bz = body_mask(zbuf, args.dilate_px, args.body_side)

        u, v, inside = project_to_color(r_depth, rgbd)
        iu = np.clip(np.nan_to_num(u).astype(int), 0, W - 1)
        iv = np.clip(np.nan_to_num(v).astype(int), 0, H - 1)
        surf = zbuf[iv, iu]
        dz = xyz[:, 2] - surf
        keep = (inside & bmask[iv, iu] & (dz > -args.depth_front) & (dz < args.depth_back)
                & (np.abs(xyz[:, 2] - bz) < 0.6))
        # 3. background cleanup: floor (height above ground, radar frame z-up) and wall (far left/right)
        height = apply_T(calib["T_rgbd_to_radar"], r_depth)[:, 2]
        torso = keep & (height > 0.9) & (height < 1.4)
        xc = float(np.median(xyz[torso, 0])) if torso.sum() > 20 else float(np.median(xyz[keep, 0]))
        bg = np.zeros(len(xyz), bool)
        if args.min_height > 0:
            bg |= height < args.min_height
        if args.max_lateral > 0:
            bg |= np.abs(xyz[:, 0] - xc) > args.max_lateral
        n_bg = int((keep & bg).sum())
        keep &= ~bg
        label = np.zeros(len(xyz), np.uint8)

        dist, loc, orient = parse_name(s)
        meta = dict(scene=s, distance_m=dist, location=loc, orientation=orient, has_phone=False,
                    fx=ci["fx"], fy=ci["fy"], ppx=ci["ppx"], ppy=ci["ppy"], width=W, height=H)
        row = dict(scene=s, distance_m=dist, location=loc, orientation=orient, crop_pts=int(keep.sum()), bg_removed=n_bg)

        bpm = None
        if s in manual:                                            # hand-drawn box overrides the finder
            x0, y0, x1, y1 = manual[s]
            bpm = np.zeros(zbuf.shape, bool)
            bpm[y0:y1 + 1, x0:x1 + 1] = True
            ph = dict(u=(x0 + x1) / 2, v=(y0 + y1) / 2, npx=int(bpm.sum()), box=(x0, x1, y0, y1))
            row["note"] = "manual phone box"
        elif args.phone_finder == "black":
            bpm = None if loc == "bare" else black_phone(rgbd, zbuf, bmask)
            if bpm is None:
                ph = None
            else:
                ys, xs = np.where(bpm)
                ph = dict(u=float(xs.mean()), v=float(ys.mean()), npx=int(bpm.sum()),
                          box=(xs.min(), xs.max(), ys.min(), ys.max()))
        else:
            ph = None if loc == "bare" else find_phone(rgbd, zbuf)
        if loc != "bare" and ph is None:
            print(f"{s}: phone not found in the image, saved without phone labels (check it)")
            row["note"] = "phone not found"
        if ph is not None:
            uu, vv, ii = project_to_color(rgbd["ptc_xyz"].astype(np.float64), rgbd)
            b = ph["box"]
            m = ii & (uu >= b[0]) & (uu <= b[1]) & (vv >= b[2]) & (vv <= b[3])
            P = rgbd["ptc_xyz"][m].astype(np.float64) @ R.T + t
            P = P[np.abs(P[:, 2] - np.median(P[:, 2])) < 0.05]
            lo, hi = np.percentile(P[:, :2], 2, axis=0), np.percentile(P[:, :2], 98, axis=0)
            zf = np.percentile(P[:, 2], 10)                      # phone front surface
            depth_ok = (xyz[:, 2] > zf - args.phone_front) & (xyz[:, 2] < zf + args.phone_back)
            pmask = (bpm if (bpm is not None or args.phone_finder == "black") else phone_blob(rgbd, zbuf)) if args.label_shape == "outline" else None
            if pmask is not None:
                grow_px = args.margin * ci["fx"] / zf                     # margin in pixels at the phone's depth
                grown = ndimage.distance_transform_edt(~pmask) <= grow_px
                in_box = inside & grown[iv, iu] & depth_ok
            else:
                in_box = ((xyz[:, 0] > lo[0] - args.margin) & (xyz[:, 0] < hi[0] + args.margin)
                          & (xyz[:, 1] > lo[1] - args.margin) & (xyz[:, 1] < hi[1] + args.margin) & depth_ok)
            keep |= in_box & inside                               # phone points are always in the crop
            label[in_box] = 1
            meta.update(has_phone=True, phone_center=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(zf)],
                        phone_size_m=[float(hi[0] - lo[0]), float(hi[1] - lo[1])], phone_box_px=[int(x) for x in b])
            row.update(phone_pts=int((label[keep] == 1).sum()),
                       phone_max_dB=round(float(db[keep & (label == 1)].max()), 1) if (keep & (label == 1)).any() else None,
                       phone_min_height=round(float(height[keep & (label == 1)].min()), 2) if (keep & (label == 1)).any() else None)
            if row["phone_pts"] == 0:
                print(f"{s}: no radar points inside the phone box (check it)")

        np.savez_compressed(os.path.join(args.out, "scenes", s + ".npz"),
                            xyz=xyz[keep].astype(np.float32), db=db[keep].astype(np.float32),
                            label=label[keep], meta=json.dumps(meta))
        row["crop_pts"] = int(keep.sum())
        rows.append(row)
        print(f"{s}: {row['crop_pts']} crop points, {row.get('phone_pts', 0)} phone", flush=True)

        # label check figure: image overlay + side view
        k = np.where(keep)[0]
        fig, ax = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw=dict(width_ratios=[1.1, 1]))
        ax[0].imshow(rgbd["reflectivity_image"])
        bl = k[label[k] == 0]
        pl = k[label[k] == 1]
        ax[0].scatter(u[bl], v[bl], s=6, c="0.75", lw=0)
        ax[0].scatter(u[pl], v[pl], s=14, c="red", lw=0)
        rows_, cols_ = np.where(bmask)
        ax[0].set_xlim(cols_.min() - 30, cols_.max() + 30)
        ax[0].set_ylim(rows_.max() + 30, rows_.min() - 30)
        if ph is not None:
            if args.label_shape == "outline" and pmask is not None:
                ax[0].contour(grown, levels=[0.5], colors="white", linewidths=1)
            else:
                b = ph["box"]
                ax[0].add_patch(plt.Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec="white", lw=1))
        ax[0].set_title(f"{s}: gray = body crop, red = phone label, white = label region")
        ax[1].scatter(xyz[bl, 2], -xyz[bl, 1], s=6, c="0.6", lw=0)
        ax[1].scatter(xyz[pl, 2], -xyz[pl, 1], s=14, c="red", lw=0)
        if ph is not None:
            ax[1].axvline(meta["phone_center"][2], color="k", lw=0.6, ls="--")
        ax[1].set_xlabel("depth from camera z [m]")
        ax[1].set_ylabel("height -y [m]")
        ax[1].set_title("side view (dashed = phone surface from RGB-D)")
        ax[1].set_aspect("equal")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "label_check", s + ".png"), dpi=90)
        plt.close(fig)

    keys = ["scene", "distance_m", "location", "orientation", "crop_pts", "bg_removed", "phone_pts", "phone_max_dB", "phone_min_height", "note"]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "prepare_settings.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    print("saved", os.path.join(args.out, "summary.csv"))


if __name__ == "__main__":
    main()
