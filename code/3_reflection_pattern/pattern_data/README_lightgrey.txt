Reflection pattern used by the detection system from 2026-11-15 (replaces phone_reflection_pattern2_result/phone_pattern_full_{phone,cloth}.npz, which stay untouched).
  pattern_phone_lightgrey.npz : 10 phones on a board under the light grey sweatshirt (phone_reflection_pattern3 light_grey1-4), key 'full'
  pattern_cloth_lightgrey.npz : the light grey sweatshirt hung alone from the ceiling (sean_cloth_reflection_pattern light_grey1-6), torso only,
                                fold highlights (> capture median + 8 dB) replaced by the surrounding level, key 'full'
  gain_lightgrey.npz          : gain = phone - cloth on a common grid (keys gain, phone, cloth, daz_deg, del_deg)
  all values = radar power at the RGB-D distance per beam (+-1 range bin), offsets from the specular direction (RGB-D surface normal), dB;
  grid 0.33 deg (azimuth) x 0.49 deg (elevation), mirrored to 4 quadrants, gaps filled, smoothed (sigma 1 cell). 11/13 calibration.
  radial gain (deg: dB): 0: +18.2, 1: +19.4, 2: +21.1, 3: +18.3, 4: +12.3, 5: +8.8, 6: +7.1, 7: +6.2, 8: +5.1, 9: +2.8, 10: +1.6, 12: +2.4, 14: +3.9
  note: phone values near 0-3 deg are close to the receiver ceiling (~128.5 dB), so the gain there may be underestimated.
  scripts: phone_reflection_pattern3_result/beams.py, build_pattern.py, gain_map.py
