# Sunflower receive aperture

[Layout comparison](results/sunflower468.png) · [180 × 32 mm coordinates](results/sunflower180x32_mm.csv) · [Final independent replay](results/sun180x32_final.csv) · [Frame timings](results/sun180x32_speed.csv)

## Experiment

Replace the crossed receive lines with 468 elements in a single plane. The circular control uses the golden angle and radius proportional to the square root of the element index. For the elongated versions, scale the spiral to an ellipse then relax the positions to prevent overlap of the 0.7 × 3.5 mm rectangles. The dimensions describe nominal face envelopes. This is a simulation of a separate receive aperture. The transmitter stays a 124 mm line with the existing forward-biased phase law, 1.04 MHz center, 300 W peak, 1.8 ms per ping, 15 pings/s, 8.1 W average transmit input and 10 RPM. No extra pings. Actual wiring, kerf, mutual coupling, calibration, transmit/receive packaging and electronics power are unverified.

The [acoustic assumptions](SINGLE_PING.md) are unchanged. The [old joint solver](COHERENT468.md) assumed a shared azimuth. This comparison reruns the X control and each sunflower through the same new solver. All results refer to single-ping localization of two points. They do not demonstrate the same visual separation on the overview display.

## Development comparisons

Each row uses 440 paired draws per target strength on the same simulated scenes. Receiver dimensions are along the face × across the face. The X control uses the existing 124 mm lines. Comparing the elongated array with the X mixes aperture length and layout. The paired 124 mm tests help isolate the effect of geometry.

| Layout | −45 dB | −55 dB | False splits in background and single controls |
|---|---:|---:|---:|
| [X](results/sunX_stress.csv) | 389 | 359 | 282/1,320 |
| [124 mm circle](results/sun124_stress.csv) | 363 | 321 | 191/1,320 |
| [124 × 24 mm](results/sun24_stress.csv) | 419 | 399 | 60/1,320 |
| [124 × 32 mm](results/sun32_stress.csv) | 427 | 399 | 63/1,320 |
| [160 × 24 mm](results/sun160x24_stress.csv) | 429 | 416 | 10/1,320 |
| [180 × 32 mm](results/sun180x32_stress.csv) | 428 | 419 | 10/1,320 |

### 180 × 32 mm validation

A [second development replay](results/sun180x32_holdout.csv) gave 641/660 and 621/660. After tuning, the [final replay](results/sun180x32_final.csv) used different bed perturbations, element calibration, noise, phases and target draws. Of 1,100 pairs per strength it recovered 1,063 at −45 dB and 1,039 at −55 dB. Tightening the spacing error tolerance from 7 cm to one inch gives 786 and 869. There were 3 false pairs in 1,100 background controls, 10 in 1,100 single −45 dB controls and 7 in 1,100 single −55 dB controls. These are per 3 m block. The trials reuse 11 simulated lake headings and the same underlying bathymetry. Each heading contributes 100 draws, with noise shared between paired conditions. These are not independent lake visits.

The first point is at 28.5–30.8 m, within ±6° azimuth and a pair midpoint of 4–8° below horizontal. The second shares the slant range, is 0–3 dB weaker, and differs in azimuth by up to 1°. The 14 inches measure elevation arc separation. The total 3D distance can be larger. An accepted result requires range within 10 cm, elevation midpoint within 0.45°, spacing within 7 cm, and a score contrast of at least 3 dB. A control split is any accepted 20–60 cm pair. These are simulated point targets with random relative phase, not extended fish.

## Processing

For each 3 m range block, attenuate diffuse interference modeled over 10.45–13.5° downward. Keep the strongest return, project its complex spatial signature out of neighboring bins within 45 cm, and search for two more candidates. Fit a common-azimuth pair first, search separate azimuths around that result, then refine both angles and amplitudes by variable projection. The gap is fitted, never supplied to the estimator. The score uses the energy improvement over a coarse shared-azimuth midpoint alternative, scaled by the residual. It is a selection statistic, not a calibrated probability or an image-brightness dip. The fixed interference model may suppress useful returns in other terrain.


## Timing and unresolved artifact

The full receiver benchmark runs the 25 ft overview and all 36 fits across 12 range blocks from 10–46 m. A rotating −55/−57 dB pair with 0.8° bearing offset is injected into each scene. The Mac M3 Pro processes shared IQ in three worker processes, with the overview in the main process. Only displayed overview rows are beamformed, plus an interpolation guard. Each block batches its three candidates to reuse the same steering matrix. Initialization, propagation simulation, ADC and compression, rendering and transport are excluded. Pipelined acquisition is assumed. The CSV repeats each of 11 pings six times. Timings characterize processing throughput, not a hardware deadline guarantee.

* The [serial implementation](results/sun180x32_serial.csv) missed all 66 deadlines.
* In the [first optimized run](results/sun180x32_loaded.csv), six frames exceeded 66.67 ms. Median was 42.9 ms with a 201.9 ms maximum.
* In the [repeat](results/sun180x32_speed.csv), median was 25.3 ms, 95th percentile 29.6 ms and maximum 31.4 ms. All 66 met the budget.

The main image still has a surface streak. Peak level in the same 9.2–18.8 ft forward, 0–5 ft deep window reached −36.9 dB relative to a −67 dB display floor. The earlier crossed layout kept it below that floor. The irregular aperture needs a better near-field imaging method before it can replace the X for general use. The statistics above are for the separate bearing estimator.

## Reproduce

Use the same Python environment as [the single-ping model](SINGLE_PING.md), with C++17 and the Mac CPU. Simulations write temporary raw caches. Run timings without simultaneous test workloads.

```sh
export SONAR_FORWARD=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python joint_holdout.py
python sun_trials.py X 40 stress
for w in 124 24 32 160x24 180x32; do
    python sunflower468.py "$w"
    python sun_trials.py "$w" 40 stress
done
python sunflower468.py 180x32 35017
python sun_trials.py 180x32 60 holdout
python sunflower468.py 180x32 92761
python sun_trials.py 180x32 100 final
python sun_bench.py 180x32
python sun_report.py
python -m unittest test_sunflower468
```
