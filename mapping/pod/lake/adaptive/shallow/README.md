# Shallow-bank survey

[Island and bank detail](zoom.png) · [Uncorrected runs](results.csv) · [Corrected runs](cal.csv) · [Bank waveforms scored by ping](wave.csv)

## Results

Eight starts of the same synthetic lake. The metric is the fraction of true contour samples with a same-depth chart point within 1 m. Missing levels fail. All levels use the existing 1 ft intervals, 25 cm sampling and 1.5 m Gaussian display smoothing. This evaluates contour location rather than raw point depth.

| Normal echoes | All | 2 ft | 3 ft |
|---|---:|---:|---:|
| 24 m grid plus previous adaptive pass | 76.70% | 0% | 0% |
| Same route with shallow gate and range correction | 85.06% | 0% | 0% |
| Same route with corrections and estimated bank | 97.12% | 89.78% | 98.59% |
| Two added loops, corrected soundings alone | 91.95% | 0% | 59.60% |
| Two added loops and estimated bank | 97.76% | 96.52% | 100% |

The additional outer and island passes total 863 m, about 9.6 active minutes at 1.5 m/s. These simulated routes are roughly 7 m offshore. With estimation the overall score exceeded 95% in all eight nominal cases, while 2 ft alone exceeded it in six. A +0.5 m perturbation to shoreline distance in the estimator reduced mean 2 ft recovery to 85.32%. This is a sensitivity test with the lake mask held fixed. A shifted shoreline in the underlying map could be worse.

## Method and limits

The old 1 m cutoff excludes 2 ft and 3 ft returns. Keep the original grid, lower the revisit gate to 0.30 m and the depression threshold to 2°. An independent range correction uses median strip residuals from four separate 4 m simulations, seeds 300–303. Unsupported calibration bins use the nearest supported value before smoothing. Field calibration is still required.

The bank experiment runs the existing 450 kHz delay beamformer for 60 pings per combination of two linear grades and four offsets. The 2 ft and 3 ft tests search a half-metre horizontal window centered on the known crossing. This isolates depth errors under favorable target association. The wave model includes motion, a surface image and receiver imperfections. It excludes breaking waves, vegetation, bottom protrusions and land scattering. The near-bank residual model uses those bins for depths below 1.37 m, retaining background strip dropouts. The weak case changes the background library only. Exact depth and shoreline are available to the synthetic echo generator. A temperature gradient, uncertain shoreline, changing water level or motion errors can reduce performance substantially.

The optional fitted map uses nearby observed depths divided by distance to a known shoreline to estimate local bank slope. A weighted fit extends only into missing cells within 4 m of both land and observed samples. The assumed shoreline matches the simulated shoreline, and the lake generator also uses distance to land, favoring this fit. The hatched region in the detail view marks estimated cells. Depths between sparse samples are uncertain, especially near shelves or cliffs. Keep estimated cells flagged in any downstream map. Raw shallow returns exist even where edge smoothing fails to produce a continuous measured contour.

## Hardware

Use independent synchronous receive sampling, programmable transmit timing and an IMU in the pod. The six receive rows on each side can feed both the mapping pipeline and a live vertical side slice. Narrow fore-aft response of the 150 mm bars limits electronic azimuth steering. Changing view direction requires reorientation or a segmented array. Live mode frame rate and multiplexed transmitting have not been validated here.

Rebuild in this folder with python. Run wave.py, calibrate.py, shallows.py, calibrated.py, maps.py and shallow_stats.py. The files cal_nominal.npz and cal_weak.npz contain example maps. The inferred mask is finite both_fit where both is missing.
