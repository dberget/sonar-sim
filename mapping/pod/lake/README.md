# Overlapping lake surveys

[Contour comparison and full chart](contours.pdf) · [Truth and depth errors](lake17.png) · [Spacing](spacing.png) · [Summary CSV](summary.csv) · [17 m grid](depths17.csv.gz)

Choose 15–16 m for a first trial. The widest tested spacing meeting 90% within 20 cm on every nominal run was **17 m** on the entire lake, **25.5 m** on water at least 1.2 m deep. Weak echoes reduced those to 16.5 and 24.5 m. Removing the downward channel separately gave 16.5 and 25 m. These thresholds describe one synthetic terrain and eight realizations, not guaranteed ranges. There is little margin at the limits. At 17 m the weakest nominal result was 90.08%.

## Measurement and scoring

37 spacings from 10–50 m × eight starting positions and noise seeds × three configurations = 888 reconstructions. One irregular 38,071 m² lake has 152,284 half-metre water cells. Each pass alternates heading. Simulated tracks stop 3 m from land or at 1.2 m water depth. That mask uses the synthetic bed to define possible tracks, including disjoint segments around an island. Time means active line distance at 1.5 m/s, excluding turns and transit between segments. No real-world navigation route is implied.

The first stage reruns the pod's 450 kHz acoustic model on six 30 m test strips per signal condition. Fixed roll bias is removed before building the empirical residual library. The second stage resamples these depth-error and dropout strips in contiguous blocks across both sides of the larger lake. It adds a direct-ray terrain visibility screen, 4° minimum depression, 1.5–25 m lateral limits and a 1 m bottom cutoff for side observations. There is no interpolation into holes. The simulated down channel adds a single centerline cell with 3.5 cm Gaussian noise. It is a design assumption. The weak trial changes the side model from 20 to 10 dB reference SNR, leaving the centerline unchanged.

The active tracks share a +1° mounting roll offset, with independent 0.3° line drift, 15 cm position error per axis and 2 cm vertical registration error per line (Gaussian standard deviations). A robust least-squares fit compares overlapping cells using signed cross-track distance as the linearized roll lever. Line corrections are regularized toward a common angle. Only the soundings and their geometry enter the fit. A 2° sign-reversal test changed the estimated angle from +1.067° to −0.933° on the example. At 50 m the coincident outer edge of opposing passes has identical signed levers. The common angle is unobservable there and a zero estimate is not a calibration.

The fused chart weights closer soundings more heavily. Fill and within-20-cm fractions use every water cell, including shallow margins, except columns explicitly marked deep. Missing cells fail the 20 cm score. Median and P90 errors use measured cells only. Summary rows average eight run-level values. Comparisons use the same observations before and after calibration. Plot examples use starting position zero. Display contours use normalized Gaussian smoothing with 1.5 m standard deviation on each map independently and mask the original holes again. Raw cells determine scores.

Model limitations include extrapolating a 4 m acoustic library to a lake up to 7.2 m deep, repeating residual patterns, linearizing roll as depth error, and omitting water-column refraction, wake, actual hull reflection, GNSS outages and rerouting. The spacing experiment cannot certify a real depth accuracy or safe route.

## Reproduction

Run these commands from this directory using the existing sonar environment.

```sh
python residuals.py
python lake.py normal side weak
python summary.py
python plot.py 17
python plot.py 24
python contours.py
python compare.py
```

The compressed 17 m CSV contains local east/north coordinates, true depth, raw depth, calibrated depth and the active track flag. Depth is positive downwards in metres. Missing measurements are NaN.
