# Five-ping array experiments at 40 m

![Held-out detections and false alarms](results/fan.png)

## Held-out results

Both designs cleared the 90% detection and 5% false-alarm targets at 160 mJ. With the stricter cutoff, the individual 95% intervals also clear both targets. B passed on point estimates at 40 mJ, with too much uncertainty to establish a >90% detection rate there.

| Design | Burst | Detections / 384 | Detection (95% interval) | False / 384 | False rate (95% interval) |
|---|---:|---:|---:|---:|---:|
| A | 8 mJ | 197 | 51.3% (46.3–56.3) | 4 | 1.0% (0.4–2.6) |
| B | 8 mJ | 239 | 62.2% (57.3–66.9) | 2 | 0.5% (0.1–1.9) |
| A | 40 mJ | 341 | 88.8% (85.3–91.6) | 4 | 1.0% (0.4–2.6) |
| B | 40 mJ | 348 | 90.6% (87.3–93.2) | 5 | 1.3% (0.6–3.0) |
| A | 160 mJ | 358 | 93.2% (90.3–95.3) | 4 | 1.0% (0.4–2.6) |
| B | 160 mJ | 362 | 94.3% (91.5–96.2) | 10 | 2.6% (1.4–4.7) |

The per-scene records (`results/fan_test_pairs.csv`, not in git) reveal two caveats at 160 mJ. For radial speeds below 3 cm/s in magnitude, both detected 50/60 fish (83.3%). For the half of scenes with a randomized range offset from the nominal rock front, A detected 167/192 (87.0%) and B 170/192 (88.5%). The corresponding zero-offset counts were 191/192 and 192/192. Motion and range distributions matter.

At 40 mJ on B the centered image after full interference suppression detected 112/384, three looks found 166, motion alignment 307, coherent virtual transmission 309 and joint processing 310. Learned beam weights alone scored 234. Adding the trained ranker with the default cutoff gave 357 hits and 11 false alarms. The stricter cutoff sacrificed nine hits to prevent six false alarms. At 160 mJ even joint processing without a trained classifier passed on point estimates for both designs. The simpler method is a useful fallback.

## Design and scoring

This is a CPU simulation with independent segment data. The same rough-rock draw as [adaptive HDR](ADAPTIVE.md) generates 4,000 sphere samples before visibility filtering plus a mud bed, a surface reflection and a moving point fish. Both heads span 320 mm vertically with 12 rows. A has two 120 mm segments per row and B has three. Each segment has its own gain and phase error, additive noise and amplitude limiter. B's amplitude is normalized by √(2/3) as in the earlier model. We use the nominal PZT transfer function and a carrier-frequency approximation for horizontal propagation.

Five 1 ms linear 380–530 kHz chirps start 60 ms apart. The transmitter alternates between −40 and +40 mm. The hull moves 1.5 m/s. Processing uses the known ping positions and the recorded transmit sequence. The five-ping burst spans 240 ms before the last echo returns. This replaces the three-ping adaptive cancellation schedule. Comparing against the earlier study confounds the transmit program, receiver geometry and software.

The scene split uses 240 training pairs, 64 development pairs, 256 independent calibration blanks and 384 test pairs per design. All methods share the same scenes. Fish-present and blank recordings share clutter and noise. Each is processed separately. A correct detection requires the single highest scoring candidate to exceed a frozen cutoff and be within 1 cm of true slant range and 20 cm of true depth at the middle ping. The detector receives channel samples without target labels. False positives are per fish-free 32 cm range window, with no full-scan correction. No horizontal accuracy requirement is imposed.

The default cutoff is the 97th percentile of each method's calibration blank maxima. Development false alarms at high drive prompted a second 99th percentile cutoff for the combined method before scoring test scenes. Both are reported. The intervals in [test results](results/fan_test.csv) are individual Wilson intervals conditional on the simulator, with no correction for comparing many combinations.

## How the software combinations work

| CSV method | Processing |
|---|---|
| plain | Backproject four frequency bands into a range and depth image, search three lateral looks on the middle ping |
| spatial | Add a loaded 12-row inverse covariance filter |
| center | Learn interference across all rows, segments and pings after aligning the estimated rock direction. Score the middle ping at center focus |
| fan | Search three lateral focuses at −15, 0 and +15 cm with per-beam power normalization |
| motion | Sum power along nine radial velocity tracks across all five shots |
| virtual | Combine the alternating transmitter positions coherently along the tracks, searching eight phase progressions |
| joint | Add the motion and coherent scores |
| learned | Use supervised complex beam weights on three adjacent depth beams across five shots, selected from six joint peaks |
| combined | Fuse three learned beam powers with motion, intensity and neighborhood features using boosted trees |
| conservative | Use the combined detector with the stricter cutoff |

These are cumulative comparisons with shared components. Even center and fan use the five-ping interference estimate. Computational imaging here is a banded adjoint backprojection. Learned beamforming uses generalized eigenvectors of fish and clutter covariance matrices on training patches. The classifier uses observable candidate features. No end-to-end neural reconstruction was assumed.

## Hardware checks

* A paired [development comparison](results/fan_dev.csv) tested parallel elements and a shallow outward fan of ±0.22° (B's center segment stays parallel). Neither angle consistently won. The main sweep uses the angled configuration. Parallel development scenes use the same angled training and calibration, so this is a transfer check.
* Total nominal energy is split equally across five shots. The 8, 40 and 160 mJ programs use normalized clipping limits 0.25, 2 and 4 respectively, with unchanged input noise. The main sweep changes both variables. [Controls](results/fan_controls.csv) vary them separately. At 160 mJ and limit 0.25, the joint peak localized only 36/64 A and 49/64 B fish before thresholding. At limit 1.12 that rose to 61/64 and 63/64. At 8 mJ and limit 4 it was 14/64 and 23/64. These are development localizations, not final detections.
* [Drive calculation](fan_drive.py) reuses the simulated PZT admittance and waveform scaling. Nominal 8, 40 and 160 mJ bursts require about 31, 69 and 138 V peak and 0.12, 0.27 and 0.54 A peak. The existing 140 V and 0.85 A simulation limits leave little voltage margin at the highest setting. The limiter units are independent of drive volts. The calculation omits component variation, power-stage losses, receiver quantization, thermal limits and ring-down.

## Limits and reproduction

This is a local search near a known 40 m slant range on the same rock family used to fit the algorithms. Fish are point targets, generally above the rock. The nominal gap references a replaced facet, not the final sphere surface. The simulator omits fish occlusion, within-ping motion, unknown hull pose and oscillator drift. Coherent fusion benefits from ideal timing. Test extended fish, unfamiliar rocks, navigation errors and scan-wide false alarms before committing to hardware.

Run from arrays/ with the dependencies in ADAPTIVE.md and Matplotlib. The temporary cache uses about 3.3 GB. Use a fresh cache directory in fan_capture.py after changing the model.

```sh
export ADAPT_SPAN=320 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python fan_capture.py dev fit cal test
python fan_run.py dev fit cal test
python fan_control.py
python fan_drive.py
python fan_score.py dev
python fan_score.py test
python fan_plot.py
python -m unittest
```
