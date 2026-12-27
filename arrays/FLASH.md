# Three flashes to see past a boulder

The camera analogy suggests varying exposure to avoid saturation. The sonar-specific addition is to **reduce illumination of the brightest object**. A weak pilot measures the rock direction. Two 100 × 5 mm transmitters spaced 80 mm vertically can then transmit the same sweep with a relative delay and inverted polarity. Their sound interferes destructively along a chosen direction. Shifting this direction a little between exposures gives different views of a multi-faceted rock.

## Locked confirmation

After the angle sweep the ±8 cm program and the decision thresholds were frozen. On 160 fresh scenes per condition, the location of a second reflective facet determined whether the method was reliable. Only its vertical displacement changed between the two rows. The same rock was also tested without a fish.

| Second reflection | A recovered | B recovered | A false | B false |
|---|---:|---:|---:|---:|
| Fixed 13 cm below the main return | 152/160 | 153/160 | 6/160 | 2/160 |
| Random from 20 cm above to 20 cm below | 141/160 | 143/160 | 55/160 | 55/160 |

The **34.4% false alarm rate** on variable rock geometry rules out using this fixed schedule and threshold as a general detector. A useful follow-up is to estimate the extent and orientation of the bright reflections from the pilot, then select cancellation angles and learn a decision threshold from diverse rock-only scenes. This needs independent validation.

[Confirmation A](results/flash_A_confirm.csv) · [Confirmation B](results/flash_B_confirm.csv)

## Fair comparison

These simulations use the 40 m continuous strip, 1,936 scatterers on soft mud and a −0.98 surface reflection. The modeled rock is 45 cm above the bed. A fish-like point is 1 m above the bed, **55 cm from the rock vertically**, at the same nominal slant range. The rock has about 31.5 dB higher unfiltered echo power. The search covers a 32 cm slant-range window with unknown location, 65 bins and 132 elevations. The receiver must declare a fish within 1 cm of the center-ping range and 20 cm of its depth. It searches only above the rock, with a 25 cm exclusion. This prior would miss targets below or very close to the rock.

Both heads use 12 rows over 160 mm. A has two 120 mm receive segments per row and B has three, for 24 and 36 channels. Their modeled horizontal bars are focused on the center track, and normalized to avoid extra signal from segment count. The simulation uses the same PZT stack for equal-area receive segments. The boat travels at 1.5 m/s. Each exposure uses 1 ms, followed by time to receive the 40 m return. The 60 ms spacing assumes there are no later interfering echoes from outside the simulated strip.

| Time | Energy | Frequency | Purpose |
|---|---:|---|---|
| 0 ms | 0.5 mJ | 380–530 kHz | Estimate the rock direction with one bar |
| 60 ms | 2 mJ | 380–455 kHz | Suppress the rock using both bars |
| 120 ms | 5.5 mJ | 455–530 kHz | Shift the cancellation direction and illuminate again |

All comparisons spend 8 mJ per side in total. The single CHIRP uses the center ping. All modes fit a continuous rock angle from the first available exposure, then suppress estimated direct and surface-image directions on receive. The combined score weights each matched-filter image by the square root of energy and downweights clipped exposures. Tracking tests five possible radial velocities from −0.15 to +0.15 m/s and combines image powers along each path. The detector receives neither fish location nor velocity. Blank scenes have the same rock and noise. Thresholds are set separately per mode using the 95th percentile of calibration blank-window maxima. All reported false rates are measured on held-out blank windows. Repeated windows in a whole scan can incur much higher false-alarm rates.

## Initial results

Each row below uses 128 calibration and 128 test windows per design. In the linear model no clipping is applied. The limited model clamps complex baseband magnitude at 0.25 in simulator units, after analog spatial combination. The level is an intentionally severe stress assumption, not a measured receiver limit.

| Illumination | Single dominant reflection, linear A / B | Single dominant reflection, limited A / B | Two reflections and motion, limited A / B |
|---|---:|---:|---:|
| One full-energy sweep | 74.2 / 74.2 | 0 / 0 | 3.9 / 3.9 |
| Three equal full-band sweeps | 78.1 / 75.8 | 0 / 0 | 4.7 / 3.9 |
| Intensity bracket, full band | 40.6 / 40.6 | 3.9 / 3.9 | 9.4 / 10.2 |
| Intensity and frequency bracket | 50.8 / 56.3 | 1.6 / 1.6 | 15.6 / 13.3 |
| Add steering maxima on either side | 46.1 / 51.6 | 0 / 0 | 8.6 / 9.4 |
| Cancel toward the rock on both bright pings | 97.7 / 99.2 | 97.7 / 99.2 | 60.9 / 62.5 |
| Cancel toward rock, all full band | 99.2 / 99.2 | 99.2 / 99.2 | 57.8 / 59.4 |

The difficult case includes a second rock reflection 4 mm farther in range, 13 cm lower, and 6 cm along track, with 30% of the main reflection amplitude. Receive errors have 0.4 dB and 3° standard deviations. The fish moves 10 cm/s radially between exposures, crossing the rock range at the middle ping. Intra-pulse Doppler and fish aspect changes are omitted. The initial fixed-cancellation results for this case had 3.1% false alarms on both heads. For the simpler limited case the corresponding rates were 3.1% and 8.6%. Some methods localize the fish frequently but fail the threshold needed to avoid declaring rock clutter a fish.

[Simple A](results/flash_A_0.csv) · [Simple B](results/flash_B_0.csv) · [Hard A](results/flash_A_1.csv) · [Hard B](results/flash_B_1.csv)

## Changing the cancellation angle

Additional trials include 0.5 dB RMS gain mismatch and 5° RMS phase mismatch on the second transmitter, fixed during each train. These are modeled transfer errors. A receive projection that also removed the local angular slope around the rock suppressed much of the nearby fish, so the final search keeps the narrower projection. Small steering shifts are defined in direction cosine relative to the first estimated rock angle. A step of 0.001 is about 0.057° or 4 cm at 40 m near the center of the beam. This is a shift in the position of a destructive interference minimum, not an angular resolution claim.

[Extra A](results/flash_A_extra.csv) · [Extra B](results/flash_B_extra.csv) · [Tracking A](results/flash_A_tracking.csv) · [Tracking B](results/flash_B_tracking.csv)


![Steering sweep](results/flash.png)

In the [A sweep](results/flash_A_angles.csv) and [B sweep](results/flash_B_angles.csv), each mode used 256 new blank calibration windows, 256 held-out blank windows and 256 paired fish windows. The second bright reflection was always 13 cm below the first. The fish moved at 0.10 m/s. The best tested order aimed the cancellation minimum about 8 cm shallower first, then 8 cm deeper on the brightest flash. The search was performed in direction cosine, so vertical shifts depend slightly on elevation. Mode names refer to motion of the cancellation direction. The camera-style brightness bracket alone had little effect on the strongest echo.

| Schedule | A recovered | B recovered | A false | B false |
|---|---:|---:|---:|---:|
| One flash | 6.6% | 8.6% | 4.7% | 7.0% |
| Fixed cancellation | 57.4% | 60.2% | 5.9% | 5.1% |
| Equal power, fixed cancellation | 70.7% | 74.6% | 3.5% | 3.5% |
| Shift ±4 cm | 76.2% | 79.7% | 7.0% | 5.5% |
| Shift ±8 cm | 92.6% | 94.1% | 6.3% | 4.3% |
| Shift ±12 cm | 77.7% | 79.7% | 5.9% | 4.7% |
| Reverse the ±4 cm order | 48.0% | 48.0% | 3.9% | 2.3% |

The ±8 cm result was selected using the above sweep. The designs share the same scene seeds. The small difference between A and B does not support choosing a higher channel count by itself. The ±8 cm exposure train clipped 0.55% and 0.47% of complex samples on A and B respectively. Single-pulse clipping was about 23% in this severe gain setting. A more linear front end should be tested before committing to the extra electronics.

## Scope and reproduction

This model represents one fish-like point and a rock with one or two coherent reflections. It omits changing aspect, multiple fish, fish below the rock, nonrigid motion, large angular errors, electrical feedthrough, multiple boulders, receiver recovery after saturation and transmit coupling. Cancellation depends on synchronized bars. The simulation uses normalized voltage, a limiter after horizontal focusing, 12 subbands for decoding, and a flat −0.98 surface reflector. The exposure weights, trial energies and calibration thresholds are experimental parameters. False rates are per local search window. The previous continuous-strip decoder used a different bottom estimator, so use the single-pulse controls here for direct comparisons.

Run from arrays/. These simulations use NumPy complex spectral propagation and matched filtering. The first stage adds a horizontal-response option to lake_strip.py that leaves previous defaults unchanged.

```sh
for design in A B; do
  python flash.py "$design"
  python flash.py "$design" stress
  python flash_followup.py "$design"
  python flash_followup.py "$design" narrow
  python flash_angles.py "$design"
  python flash_confirm.py "$design"
done
MPLBACKEND=Agg python plot_flash.py
OMP_NUM_THREADS=4 python -m unittest
```
