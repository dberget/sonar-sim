# Adaptive survey and one-foot contour check

[Routes](routes_nominal.png) · [Contours](contours_nominal.png) · [Route sweep](scores.csv) · [Revisit trials](check.csv) · [Contour offsets](offsets.csv)

## Decision

The benchmark is the share of all water cells within 20 cm of true depth on a 15 m grid for the same start and signal condition. Missing cells fail. With ordinary echoes one 800 m arc matched or beat that grid in 23 of 24 trials. With weak echoes it did so in 1 of 24. At 1.5 m/s the nominal active distance saving is 79 m or 53 seconds. Time excludes turns and repositioning. The 15 m grid remains competitive for a new survey.

| Configuration | Active m | Filled % | Within 20 cm, whole lake % | P95 absolute depth error on filled cells, cm | Matched 15 m |
|---|---:|---:|---:|---:|---:|
| Normal 15 m | 2345 | 93.26 | 90.75 | 11.69 | Reference |
| Normal 24 m | 1466 | 89.27 | 87.06 | 12.86 | 0/24 |
| Normal + arc | 2266 | 93.34 | 91.01 | 11.00 | 23/24 |
| Normal + arc + line | 2545 | 93.58 | 91.15 | 11.09 | 24/24 |
| Weak 15 m | 2345 | 93.25 | 90.67 | 11.66 | Reference |
| Weak 24 m | 1466 | 87.95 | 85.58 | 13.32 | 0/24 |
| Weak + arc | 2265 | 92.85 | 90.40 | 11.31 | 1/24 |
| Weak + arc + line | 2532 | 93.27 | 90.75 | 11.24 | 18/24 |
| Weak + arc + two further passes | 2796 | 93.58 | 91.03 | 11.09 | 23/24 |

The first scoring rule overvalued long shallow rays (first.csv). A revision penalizes grazing rays using distance from a known shoreline as a rough depth proxy. In the revised sweep a 700 m budget was the shortest tested to beat the nominal mean but matched only six of eight starts. An 800 m budget passed all eight initial cases. This selection was tuned on one lake. The repeat test holds eight starting surveys fixed and runs three revisit error draws per start including the original.

## Method

The [lake experiment](../README.md) supplies residuals and grid passes. Ranking uses shoreline, missing observations, confidence weights and depth disagreement. It scores contiguous arcs on smoothed distance contours. The simulator checks depths separately. Grid eligibility uses prior knowledge of shallow areas. The initial grid estimates roll from overlap differences. Each revisit fits roll from overlap with the fused map. The curved model assigns cells to the closest path point, tests visibility and adds empirical strip errors. It approximates beams around turns and assumes constant bias per pass. Wake, water-level changes, refraction and correlated position drift are omitted.

Run planner.py, validate.py, report.py, atlas.py and offsets.py with python. In check.csv one denotes the 800 m budget, line the second straight pass, arc an alternative second curved pass, and three the third revisit after line. The two *_paths.npz files contain example grids, tracks and revisits for start zero, draw zero.

## Garmin comparison

[Garmin](https://www.garmin.com/en-US/newsroom/press-release/marine/garmin-navionics-marine-cartography-now-available-in-flagship-gpsmap-chartplotter-series/) advertises up to one-foot contours. [Accuracy depends on local sources](https://support.garmin.com/en-US/?faq=0SiTMEXtHr6iz0kzQAEyR7).

As an internal test 96.73% of measured cells and 90.29% of all cells were within half a foot for nominal echoes plus one arc. For the example, offsets.py samples contours every 25 cm after identical 1.5 m Gaussian smoothing and masking. 94.46% of drawn samples fall within 1 m of the true contour at that depth. Only 79.11% of true samples have a drawn match within 1 m. The 2 ft and 3 ft contours are absent. Missing levels count as infinite distance.

For parity testing, compare dated licensed chart data and our map against the same independent real-lake soundings, corrected to a common water level and coordinate system. Measure depth bias, P95 error, both directions of contour offset, missing coverage and errors showing water deeper than it is. Report shoals separately and withhold reference data from calibration and routing. No real Garmin chart was measured here.
