# Multimodal Concealed Phone Detection System

Capstone project, Rice University (ECE). Yung-Hsin (Sean) Tsai; supervised by Prof. Ashutosh Sabharwal.

A 300–330 GHz FMCW imaging radar, calibrated to an Intel RealSense D415 RGB-D camera, locates a phone hidden under clothing from a single view at 2.5–4.8 m. A measured, incidence-angle-dependent **reflection pattern** (phone under cloth vs. cloth alone) is combined with three simple cues at equal weights to score every 2 cm spot on the body. No model training is needed.

**Main result:** with all settings fixed on sets 1–16, the detector's top guess is within 3 cm of the phone in 12 of 19 unseen scans, and one of its top three guesses is within 3 cm in 16 of 19.

## Repository layout

```
midterm_report/      midterm report (LaTeX source + PDF)
final_report/
  main.tex            final report, IEEE conference format (IEEEtran)
  figures/            all figures used by main.tex
code/
  1_radar/            raw radar scan -> radar point cloud
  2_body_crop_labels/ radar-camera projection, body crop, automatic phone labels, 2D body-plane maps
  3_reflection_pattern/ reflection-pattern measurement scripts + the measured patterns (pattern_data/)
  4_features/         per-spot window features (light-grey garment: sets 1-16; white T-shirt: sets 17-35)
  5_detector_eval/    fixed detector, evaluations, tuning-vs-fixed experiment, no-phone checks
  6_figures/          scripts that draw the report figures
```

## Build the report

Open `final_report/` as an Overleaf project, or run locally:

```bash
cd final_report
pdflatex main.tex
pdflatex main.tex      # second pass resolves figure/table references
```

The references are written in `main.tex` (`thebibliography`), so no `.bib` file or BibTeX run is needed.

## Reproduce the results

The raw radar and RGB-D scans (about several GB) are kept on the lab machine and are **not** in this repository. Paths at the top of each script point to the lab folders and must be edited to run elsewhere.

| Step | Script(s) | Output |
|---|---|---|
| 1. Radar point cloud | `code/1_radar/preprocess_radar_data_v2.py --combine mean4 --select peaks --detector floor --floor-db 25 --save --no-plot` (reads the `.bin` via `radar_bin_adapter.py`; `single_scan.m` is the capture script) | radar point cloud per scan |
| 2. Body crop + labels | `code/2_body_crop_labels/prepare_data.py --calib rgbd_radar_calib_11_13_26.npy --manual-phones manual_phones_v6.json --dilate-px 20 --depth-front 0.1 --depth-back 0.45 --body-side 0.2 --phone-finder black --label-shape outline --margin 0.04 --phone-front 0.15 --phone-back 0.3 --min-height 0.4 --max-lateral 0.45` (sets 1–16 use the 11/04 calibration) | body points with phone labels |
| 3. 2D body-plane maps | `code/2_body_crop_labels/point_offsets_2d*.py` | 2D `.npz` per scan |
| 4. Reflection pattern | `code/3_reflection_pattern/beams.py`, `build_pattern.py`, `gain_map.py` | `pattern_data/*.npz` (included) |
| 5. Features | `code/4_features/<garment>/features_v3.py` (uses `windows_v3.py`, `reflection2d_v2.py`, `body_regions.py`) | `feat_v3_<scene>.npz` |
| 6. Fixed detector, 19 unseen sets (Table II) | `code/5_detector_eval/heldout_eval.py`, `heldout_eval_27_35.py` with `frozen_config.json` (+ addendum) | top-1 / top-3, thresholds |
| 7. Tuning vs. fixed detector (Sec. III-B) | `build_dataset9.py` -> `full_run.py` -> `select.py` (split in `split.json`) | 48 configurations, held-out scores |
| 8. Presence / failure analysis (Sec. III-C) | `nophone_bright_spots.py`, `nophone_absolute_db.py`, `waist_phones.py` | waist hot spots, trouser-phone power |
| Figures | Fig. 2, 4: `code/6_figures/cv_figs.py`; Fig. 5: `plot_report_fig5.py`; Fig. 3: reflection-pattern plots (`gain_map.py`); Fig. 1: setup photo | `final_report/figures/` |

### Requirements

Python 3.9+, `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `lightgbm` (only for the tuning experiment), `Pillow`; MATLAB for radar capture.
