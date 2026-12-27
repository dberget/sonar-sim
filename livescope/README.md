# What is inside a LiveScope, and does our simulator draw the same picture?

2026-12-19. The unit is Garmin's LiveScope Plus transducer, the **LVS34**. No teardown or FCC internal photo was found, so the inside is worked out from Garmin's specs and drawings.

## Short answer

- **The build is well supported.** Three strips of 156 elements, side by side, crossed in an X at 22.5 degrees. Garmin's own manual drawings show the strips, their elements and the tilt.
- **The wiring is likely, not proven.** Fixed 90 degree wiring, with pitch aiming the beam, fits every published number and the pattern in real footage.
- **The picture match is partial.** The literal 468-element build follows the real blur pattern weakly, and only with the fan aimed 4.5 degrees lower than Garmin's drawing shows.
- **What this supports:** our geometry and beam arithmetic. **What it does not:** loudness, mud, or any "percent of fish found" figure.

## The build (`builds/lvs34.json`, one line of data per element)

| Part | Value | Label | Where from |
|---|---|---|---|
| Shell | 161.7 long x 77.5 high x 47.8 mm wide | stated | Garmin [LVS34 manual](https://www8.garmin.com/manuals/webhelp/GUID-B524FC8E-CB9A-4156-B565-59B23B4E0E6F/EN-US/Livescope_Plus_LVS34_Install_EN-US.pdf) |
| What the size covers | body only, no cable boot or knob | measured on drawing | [ice manual](https://static.garmin.com/pumac/LiveScope_Plus_Ice_Fishing_Transducer_Only_Install_EN-US.pdf) page 3: outline 675 x 324 px = 2.083; 161.7 / 77.5 = 2.086. Scale 0.24 mm per px |
| Which way it sits | length runs fore and aft, width side to side; facing forward, the whole body turns 22.5 degrees nose-up | measured on drawing | same |
| Arrays, length, elements | 3; 146 mm; 156 each; "X-configuration array: Yes" | stated | Garmin catalogue page 5, read on [a copy](https://manuals.plus/m/c5326c5f30b14dee566b3b19a61fc5ad92175fedf4db45c71e1e9b20091c5bc4). Garmin's 2026 catalogue no longer prints these rows |
| Tilt | -22.5, 0, +22.5 degrees | measured on drawing | three line fits: 22.51, 22.52, 22.53. Worked out from the specs first. [US 10,890,660](https://patents.google.com/patent/US10890660) also says 22.5 |
| X means | strips side by side across the width, each tipped up or down in the fan | seen on drawing | manual pages 7 and 8. Not strips twisted within one face |
| Pitch | 0.936 mm | worked out | 146 / 156 |
| Strip width | about 4.7 mm | worked out | 20 degree view at 800 kHz: 0.886 x 1.85 / radians(20). At 530 and 1,100 kHz the same strip gives 30 and 15 degrees |
| Wall, window, depth | 2.5, 1.5, 8 mm | guess | |
| Largest active face | 156.7 x 10.9 mm per strip | worked out, using the guessed wall | 161.7 - 5; 47.8 / 3 - 5 |
| Band, fan, power | 530 to 1,100 kHz; 135 x 20 degrees; 500 W | stated | catalogue and manual |

**It fits** (`fits.py`, `lvs34_section.png`): all 8 corners of all 468 elements are inside, 1.5 mm from the outline (the window), 6.5 mm from the sides, 10.3 mm between strips. The shell could hold tilts up to 27 degrees.

## The signal scheme

| Part | Value | Label | Why |
|---|---|---|---|
| Steering | by pitch, 90 degrees per element | worked out | 1,100 kHz goes to 21.1 degrees and 530 to 48.2. Steps of 45, 60, 120 or 180 do not cover 22.5 to 45. Garmin owns US 8,811,120, which describes this wiring |
| Slices | 6 of 22.5 degrees, two per strip | worked out | 135 / 6, as in Fig. 14 of US 10,890,660 |
| Wires | about 12, or 6 pairs | worked out | retailers list a 21-pin plug; 468 channels would need electronics inside the head |
| Listening, pulse, firing order | matched filter, one flat sweep, sides in turn | guess | |

Phase steering with all 468 elements also fits the shell. The spacing is 0.70 wavelengths at 1,100 kHz, which makes false copies, but a full sweep smears them to -19 dB; averaging 5 single pitches leaves them at -7. So the ghost in the 5-pitch picture is mostly that shortcut, and does not rule phase steering out.

## Real footage against the literal build

197 frames from [this clip](https://www.youtube.com/watch?v=tprTu07KvJg): one lake, one unit, one evening. Alternate 30 second blocks held out. 12 simulated lakes. Screen contrast and brightness fitted on the practice half. Aim was set from the seams seen in the clip.

| Held-out result | Pitch-steered, aim 72 | Same, Garmin's aim 67.5 | Every element its own channel | Real half against real half |
|---|---|---|---|---|
| Follows the blur pattern, lake by lake (1 = perfect) | **0.23 +/- 0.05** | -0.07 +/- 0.04 | 0.08 +/- 0.05 | 0.37 |
| Same, 12 lakes pooled | 0.02 | -0.28 | 0.00 | 0.37 |
| Water-side blur error | **19%** | 20% | 26% | 12% |
| Mud-side blur error | 28% | 29% | **15%** | 10% |
| Bottom thickness error | **15%** | 26% | 33% | 3% |

- **The pooled score is fragile.** An earlier strip-only model (`sim.py`, `fitted.py`) scored 0.29 pooled; the literal build does not repeat that. Lake by lake the two agree (0.20 and 0.23). Trust the lake-by-lake row.
- **On the practice half the own-channel design fitted slightly better** (misfit 0.53 against 0.84), because it does better on the mud side.
- **The strongest evidence is the footage itself.** Real blur resets near 27 and 50 degrees below level. With spacing left free, the halves give 23 and 24 degrees (resampled 22 to 25.7). Predicted before measuring: 22.5.
- **Seam position is unexplained.** Garmin's forward drawing puts seams at 22.5 and 45; the fan lines on the real screen put them at 17.5 and 40.
- **Blind first run** (`results/match.json`, nothing fitted to blur): bottom 44% too thin.
- **The ghost under the real bottom** is poorly explained by a surface bounce (0.52; real halves agree at 0.94).

## LVS32 check (`results/prediction_lvs32.json`)

Only the element count changed, 156 to 96. Separation was defined first as the mean -3 dB width over a slice. Garmin's 14 and 22 inches were already known, so this is not blind.

| At 100 ft | Model | Published |
|---|---|---|
| LVS34 | 17.5 in | 14 in |
| LVS32 | 28.5 in | 22 in |
| Ratio | 1.63 | 1.57 (1.48 to 1.67 with rounding) |

The ratio holds. The absolute figures miss by 25 to 30%, so Garmin defines separation more generously, or the beams are sharper than modeled. Any wiring would give a similar ratio. Whether the LVS32 is an X was not settled; its size (136.4 x 96.5 x 44.5 mm) came from a search result, and its layout here is a guess.

## Cost per lake

60,000 specks, one thread: 13 s and 0.4 GB pitch-steered, 78 s and 2.8 GB with every element on its own channel. No Colab GPU is needed.

## The existing simulator

`crosscheck.py`: `../mapping/focus.py` agrees with an exact sum at 0.998 to 0.999 at 390 to 510 kHz. It rounds arrival times, so expect worse near 1,100 kHz. The element sum here matches the textbook beam formula to 0.0003.

## Cautions

- The water-side measure and the aim were chosen after seeing both halves. Another lake or unit is the real test.
- Screen brightness is not true loudness. Mud has no depth in these lakes.
- Our 6 squares cannot tell depth, so their panel in `three_units_same_lake.png` is smeared by design.

## Files

| File | What it does |
|---|---|
| `make_builds.py`, `builds/*.json` | element tables for the LVS34, LVS32 and our 6 squares |
| `fits.py`, `lvs34_section.png` | shell check and to-scale drawing |
| `elements.py` | the element-by-element simulator, both schemes |
| `diagnose.py`, `literal.py`, `fitted_tools.py` | scores for the literal build (12 lakes; 6 lakes and 3 aims) |
| `three_units.py`, `three_units_same_lake.png` | the same lake through each build |
| `unit.py`, `sim.py`, `compare.py`, `fitted.py`, `pictures.py` | the first, strip-only model |
| `teeth.py`, `ghost.py`, `crosscheck.py`, `predict_lvs32.py` | single tests |
| `measure.py`, `calibrate.py`, `real_map.py` | read real frames |

Rerun: `python make_builds.py`, `python fits.py`, `python elements.py checks`, `python -I diagnose.py results/real_summary.npz` (needs the phased lakes from `elements.py lake lvs34 phased <10 to 21> 67.5`, linked as `diag_phased_<n>.npy`). Picture caches are not kept. `crosscheck.py` runs from `../mapping`.
