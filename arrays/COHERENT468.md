# Three-strip coherent reception at 10 RPM

[Comparison plot](results/coherent468.png) · [Solver](coherent468.py) · [Randomized replay](joint_trials.py) · [Frame benchmark](joint_bench.py)

The [existing one-ping hardware model](SINGLE_PING.md) stays at 300 W electrical burst power, 1.8 ms at 15 pings/s (8.1 W average transmit power), 1.04 MHz, 46 m range and 10 RPM. It uses the forward-biased transmit law. All 468 complex received signals are now used for both selection and fine bearing estimation. The reference system already sampled them for the overview. This adds computation. Total electronics power has not been measured.

## Separation results

Each rate includes misses. Each pair has 440 trials per source level. The first three rows put equal point returns 35.56 cm apart on an elevation arc at 30.48 m. Both share one azimuth per trial, randomized within ±6° of transmit. Their center elevation is 4–8° below horizontal. Echo phases vary independently.

| Test | −45 dB | −55 dB |
|---|---:|---:|
| [Original lake, new estimator](results/coherent_baseline_forward.csv) | 432/440 | 413/440 |
| [New lake replay, center strip only](results/coherent_center_forward.csv) | 336/440 | 280/440 |
| [Same replay, all three](results/coherent_fresh_forward.csv) | 436/440 | 416/440 |
| [Unequal returns with angle and range variation](results/coherent_stress_forward.csv) | 358/440 | 311/440 |
| [Random separation, 21–61 cm](results/coherent_spacing_forward.csv) | 411/440 | 398/440 |

The new replay shifts each heading 2°, perturbs bed positions and scattering signs, changes the calibration draw and uses fresh target and noise seeds. All 40 trials at each of the 11 headings share a simulated background. The two center-versus-all runs use identical data, with outer channels excluded from range selection and bearing fitting for the center control. In the harder scene the first point's range varies from 28.5–30.8 m, the second is at that same slant range with up to 1° azimuth difference and 0–3 dB lower strength. Only 410 and 387 pairs respectively made it through range selection. The nominal benefit does not extend to this entire population.

A correct pair must have range within 10 cm, estimated midpoint within 0.45°, spacing error below 7 cm and at least 3 dB of model-score contrast. Tightening the spacing tolerance to one inch reduces successes in the fresh test to 339 and 302 out of 440. The new replay produced one false split in 440 background controls and one in each 440 single-point controls at −45 and −55 dB. These are per 28–31 m search block, with shared noise and background across controls. A false split means any accepted pair 20–60 cm apart. No whole-frame false alarm rate follows.

## Estimator and limits

The processor searches two range peaks per 3 m block, separated by at least 45 cm, across 10–46 m. It projects out steering vectors spanning 10.5–15.5° downward to reduce bottom interference. This fixed rejection zone is specific to this scene. The solver uses complex spherical steering with rotation and the sampled pulse envelope. It tests a single return against two returns at unknown elevations 2–9.5° on a 0.05° grid. The allowed angular gap is 0.2–2°. It searches shared azimuth on a 0.5° grid within ±9°, pruning around the strongest response. It solves for two complex amplitudes analytically and rejects weak improvements, poor fits and amplitude ratios below 0.3. No 14-inch separation is supplied to the fit.

The 3 dB criterion here compares the best fit with an alternative constrained to put a source at the midpoint, scaled by residual variance. It measures profile likelihood contrast under a simplified noise model. It does not measure the brightness valley of the overview. For comparison, coherently aligning the strips before applying the previous MUSIC estimator on acquired cells yielded 362/440 and 279/440 on the same fresh pairs. The high rates require the joint model. The MUSIC diagnostic is excluded from frame timing.

## Frame budget

[66 timed frames](results/coherent_speed_forward.csv) repeat 11 moving-head pings six times on an Apple M3 Pro. The final run measured 27.4 ms median, 33.0 ms at the 95th percentile and 35.8 ms maximum. A prior run peaked at 47.6 ms. Both fit the 66.7 ms interval with pipelined acquisition. This times the full 468-channel overview, selection and up to 24 fits from compressed IQ. It excludes table setup, ADC, pulse compression, transport, rendering and scene simulation. The benchmark uses a stationary −55 dB pair seen at successive angles during rotation. Outside the central beam it can be missed. The near-surface streak stayed below −94 dB relative to the display reference across those pings, beneath the −67 dB display floor.

The assumptions about transducer sensitivity, calibration, independent receiver noise, point scattering, perfect rotation knowledge, and physical packaging in the previous model remain unverified. A moving or extended fish, changed slope, or position error could weaken the result.

## Reproduction

From arrays/, run with the project's Python environment and a C++17 compiler. The first commands rebuild both temporary lake caches.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 SONAR_FORWARD=1
python ping468.py
python joint_holdout.py
for mode in baseline fresh center spacing stress; do
    python joint_trials.py "$mode"
done
python joint_bench.py
python joint_report.py
python -m unittest test_coherent468
```
