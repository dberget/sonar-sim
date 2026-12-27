# Transom mapper simulation

[Comparison plot](survey.png) · [Pod overview](README.md)

Each scenario covers 17,280 grid cells in six 30 m passes. Each 0.5 m cell needs at least three accepted estimates. Absolute depth errors and fractions over 50 cm use filled cells only. The within-20-cm score uses **all** cells, counting empty ones as failures. No smoothing or hole filling was added. Results reuse the same six synthetic beds, so nearby cells and repeated scenarios are correlated.

| Scenario | Offset (m) | Filled | Median (cm) | P90 (cm) | Over 50 cm | Within 20 cm of truth, all cells |
|---|---|---:|---:|---:|---:|---:|
| 0.1° roll uncertainty | 1-25 | 92.5% | 2.5 | 10.0 | 1.5% | 89.1% |
| 0.3° roll uncertainty | 1-25 | 92.5% | 3.2 | 12.1 | 1.4% | 88.8% |
| 0.3° and weak echoes | 1-25 | 89.0% | 3.1 | 12.1 | 1.4% | 85.3% |
| 0.3° plus 1° fixed error | 1-25 | 92.5% | 23.6 | 47.3 | 7.6% | 40.5% |
| 0.1° roll uncertainty | 1-5 | 87.6% | 1.1 | 2.2 | 0.1% | 87.4% |
| 0.3° roll uncertainty | 1-5 | 87.6% | 1.0 | 2.7 | 0.1% | 87.4% |
| 0.3° and weak echoes | 1-5 | 87.6% | 1.0 | 2.7 | 0.1% | 87.4% |
| 0.3° plus 1° fixed error | 1-5 | 87.6% | 6.4 | 9.7 | 0.1% | 87.3% |
| 0.1° roll uncertainty | 5-10 | 100.0% | 1.1 | 2.6 | 1.6% | 97.9% |
| 0.3° roll uncertainty | 5-10 | 100.0% | 1.9 | 4.5 | 1.6% | 97.9% |
| 0.3° and weak echoes | 5-10 | 100.0% | 2.0 | 4.5 | 1.7% | 97.8% |
| 0.3° plus 1° fixed error | 5-10 | 100.0% | 13.3 | 18.0 | 1.7% | 95.1% |
| 0.1° roll uncertainty | 10-15 | 99.3% | 2.9 | 7.6 | 1.3% | 96.8% |
| 0.3° roll uncertainty | 10-15 | 99.3% | 3.8 | 10.2 | 1.3% | 96.7% |
| 0.3° and weak echoes | 10-15 | 99.2% | 3.8 | 10.2 | 1.2% | 96.6% |
| 0.3° plus 1° fixed error | 10-15 | 99.3% | 23.5 | 33.2 | 1.8% | 28.7% |
| 0.1° roll uncertainty | 15-20 | 95.6% | 6.3 | 11.6 | 2.4% | 89.9% |
| 0.3° roll uncertainty | 15-20 | 95.6% | 6.3 | 14.8 | 2.3% | 89.6% |
| 0.3° and weak echoes | 15-20 | 93.0% | 6.3 | 15.1 | 2.4% | 87.3% |
| 0.3° plus 1° fixed error | 15-20 | 95.7% | 35.7 | 46.3 | 6.7% | 0.3% |
| 0.1° roll uncertainty | 20-25 | 79.0% | 7.2 | 15.7 | 1.5% | 73.1% |
| 0.3° roll uncertainty | 20-25 | 79.0% | 7.8 | 18.1 | 1.4% | 72.2% |
| 0.3° and weak echoes | 20-25 | 65.0% | 8.1 | 20.8 | 1.5% | 58.0% |
| 0.3° plus 1° fixed error | 20-25 | 78.9% | 45.2 | 57.8 | 30.0% | 0.5% |

## Scope

The test runs the actual mud.py echo model and consumer.py delay beamformer with the CAD row positions and a 150 mm aperture. A flat transom with 170 mm draft puts the side transmitter 213 mm below calm water. Each 30 m pass has 134 side pings 150 ms apart, 1.5 m/s speed, ±3° roll, ±1.5° yaw, ±12 cm heave and a 5 cm surface disturbance parameter. Lake seeds 200–205 have 4 m reference depth, humps, slope, rocks, mud, weeds and surface reflections. The visor uses the existing 20 mm diffraction approximation.

Each case uses 450 kHz center frequency and 60 kHz bandwidth. Nominal echoes use the model's 20 dB relative signal-to-noise setting near 15 m. Weak echoes use 10 dB. Roll uncertainty denotes the standard deviation of a constant Gaussian offset drawn once per pass. Additional ping jitter has 30% of that standard deviation. The fixed error case adds +1° to the nominal angle used to reconstruct the same echoes. It models uncorrected sensor-to-array misalignment. A tilted bracket can be compensated if the head measures its own orientation accurately.

The 1–25 m strip is on **one side**. No downward depth estimate, second side or motor was simulated. Depth truth is the smooth bed under rocks and weed returns. Heave, draft, yaw and horizontal positioning are assumed known. This model excludes hull reflections, bubbles, transom flex, sound-speed gradients, transmit recovery and electronic interference between shots. The separate line-of-sight check cannot establish drag or impact resistance.

## Reproduce

From mapping/pod run `python survey.py 6`, then use the same interpreter for plot.py and report.py. The acoustic simulation uses CPU PyTorch with four workers.
