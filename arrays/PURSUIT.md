# What survives outside the center beam?

**Decision for the next simulation.** Keep the two plain 100 mm transmit bars. Preserve individual receiver signals. Explore clutter rejection and separate target motion correction before increasing power or adding high-voltage beam steering. The 90% result is conditional on scene, range acquisition and target strength.

![Receiver focus and blind range comparison](results/pursuit.png)

## Why the offset mattered

[Exact rerun and controls](results/offaxis_control.csv) use the same seeds, original 16-channel B, 80 mm TX separation, opposing sweeps, one −55 dB point 1 m above a distributed bed at 40 m, depths within 20 cm. The current design has two 180 mm receive segments per row. Their fixed center weights are the dominant problem.

| Test at +18 cm | Both recovered | False pairs |
|---|---:|---:|
| Original 8 mJ | 58.7% | 1.17% |
| 16 mJ, fixed beam | 77.3% | 2.64% |
| 8 mJ, RX aimed at known offset | 93.0% | 0.39% |
| 16 mJ, RX aimed at known offset | 95.9% | 2.15% |

The centered 8 mJ reference was 94.4%. Across five band centers, mean modeled signal power at +18 cm falls 3.69 dB using fixed weights and 0.84 dB after refocusing. The 2.85 dB difference comes from combining the columns. This diagnostic receives the true position. It establishes the cause, not an autonomous detection rate. The 16 mJ condition is a mathematical amplitude scaling, with no driver or cavitation feasibility claim.

## Choosing the beam without position or speed labels

[Metal confirmation](results/pursuit_confirm.csv) uses 1,024 empty cells for the threshold and another 1,024 cells for each held-out condition, sharing eight hardware draws. The processor fits the bed across all horizontal segments, removes one complex bed term per segment per band and searches five along-track positions, three subcell offsets and radial velocity hypotheses of 0 and ±0.5 m/s. Frequency-dependent templates include TX separation and Doppler time scaling. Five positions cover ±32 cm. The detector excludes candidates within 38 cm of the estimated bottom and penalizes leakage proportional to its fitted power. Fish close to the bed are a deliberate blind spot.

The table shows the minimum and maximum across six cases at ±18 cm and 0 or ±0.45 m/s, 8 mJ per side. The target range cell is supplied. The processor does not receive target position or velocity. B keeps 36 cm horizontal length and A keeps 24 cm. Increasing row count adds receive area. Segment signals share the horizontal aperture, with their own modeled impedance, channel errors and noise.

| Layout | RX channels | Both recovered | False pairs |
|---|---:|---:|---:|
| B, 2 × 8 | 16 | 81.3–88.4% | 2.25% |
| B, 3 × 8 | 24 | 85.8–88.2% | 0.59% |
| A, split into 2 × 12 | 24 | 94.0–95.5% | 0.78% |
| B, 3 × 12 | 36 | 94.1–96.5% | 1.56% |
| B, 3 × 16 | 48 | 96.0–97.9% | 1.86% |

For B 3 × 12 at −18 cm and +0.45 m/s the center-only fit scored 51.6%, lateral search scored 90.6% and adding Doppler templates reached 94.1%. At +30 cm and −0.72 m/s the combined fit fell to 86.9%. Eight independently delayed patches per transmitter were modeled with aim points −6 and −2 cm, allowing for vessel travel. [Plain bars](results/offaxis_plain.csv) reached 94.1–96.4% in the four matched 36-channel cases. The largest difference from active steering was under 0.11 percentage point. No TX steering gain is established. Independent amplifiers and routing losses are idealized.

Exploration used [steering](results/pursuit_screen.csv), [array size](results/pursuit_sizes.csv), [initial validation](results/pursuit_validate.csv) and [bottom exclusion](results/pursuit_gap.csv) trials before confirmation. Their thresholds and seeds differ.

## Irregular pings

- Within 1 ms, three 220 μs gates on opposing continuous sweeps begin at 10, 390, 770 μs or 10, 273, 770 μs. On B 3 × 12, regular bursts reached 91.8–94.2% and irregular bursts 91.8–93.8%. False pairs were 0.98% and 0.78%. The uninterrupted sweep was stronger. All spend 8 mJ, so shorter duty implies greater instantaneous drive.
- [Five separate pings](results/ping_train.csv) share 8 mJ across 320 ms. Of 512 reproducible irregular schedules, the lowest maximum false speed peak used ping times 0, 92.35, 196.89, 259.10 and 320 ms. Compared with equal 80 ms gaps, the highest competing response outside ±6 mm/s fell from −3.02 to −7.74 dB.
- This second test starts with one focused range track at 15 dB total SNR. Unknown speeds are ±6–40 mm/s. With 0.1 mm RMS range jitter, speed within 3 mm/s rose from 99.3% to 99.5%. An equally strong stationary reflector cut it to 48.4%. At 0.5 mm jitter without clutter the irregular train fell to 28.0%, versus 34.1% evenly spaced. The model includes phase and range migration, not lake-scale interference or changing fish aspect.

## Continuous-bottom challenge

[Original 16-channel B](results/strip_8_0.csv) and [36-channel B with extra clutter rejection](results/strip_12_1.csv) use different scene seeds and processors. Comparisons between head versions combine those changes. Within a run every drive sees the same scenes. The improved detector also removes a local bed-direction derivative and can project out one strong obstacle. This range search uses stationary centered targets. It is separate from the off-axis and motion test.

There are 1,936 scatterers spanning 2.42 m of slant range around 40 m, random along-track location, 3.5 cm RMS rock or 6 mm mud relief, and a flat pressure reflection coefficient of −0.98 with the transducer 25 cm below the surface. Direct, one-leg and two-leg surface paths use image sources. Horizontal directivity is evaluated at the carrier. Vertical delays use individual paths and frequency-dependent steering. Echoes from other range cells overlap in the receive spectrum before decoding. The model uses band-limited electrical and acoustic responses, reference bed RMS over 25 mm, and a 55 ms gap where specified. The unobservable isolated control separates transmit streams without displacing the boat between firings.

The receiver searches 65 bins from 39.84 to 40.16 m. The target range is uniform within ±13.5 cm. Success requires the strongest accepted range within 1 cm and depths within 20 cm. One target means a point 1 m above the bed plus bed depth recovery. Two means two points at 1 and 2 m above the bed in the same slant-range cell. False-window thresholds use 128 empty windows per terrain and mode aiming for 5%, then 128 new windows. A threshold calibrated separately for each terrain is optimistic. The detector takes the strongest peak and then another separated elevation at that range. A whole-lake acquisition system would need to handle multiple ranges and estimate the number of returns.

| 36-channel rock trial | Bed + point | Two points | Empty window alarm |
|---|---:|---:|---:|
| One TX | 43.8% | 59.4% | 3.9% |
| Simultaneous opposite sweeps | 33.6% | 64.1% | 1.6% |
| Half-ms sequential sweeps | 40.6% | 72.7% | 5.5% |
| Full 55 ms gap | 75.0% | 86.7% | 2.3% |
| Ideal isolated simultaneous streams | 90.6% | 93.0% | 3.1% |

The alternating result is 111/128, with an approximate 95% Wilson interval of 80–92% conditional on this calibration. It does not demonstrate 90% reliability. On mud (−15 dB) the opposing pair recovered 128/128 two-point scenes with 6.25% false windows. With a +15 dB boulder [at the same range](results/coincident_12_1.csv), every drive failed all 128 accepted two-point trials. That is a critical failure of this detector. Low cross-correlation at one delay does not guarantee rejection across a continuous strip. The recorded integrated cross-to-auto power ratio for full-band opposing slopes is about 0 dB under white, equal-power delay scattering, computed from the sum of squared spectral products. This ratio is not the final image clutter level.

## Can the bottom re-lock the phase?

[Phase sweep](results/relock.csv) used 192 scenes per terrain, 55 ms between shots, ±0.5, ±1.5 and ±3 mm heave plus zero, ±15° relative TX phase and static RX mismatch drawn within ±1.5 dB and ±8°. A first-shot bearing estimate removes the predicted TX path difference before summing the cross spectrum. This estimates relative phase at the carrier, not unwrapped heave. The heave term uses the nominal bed angle across the short strip. Each test includes thermal noise and a 1.5 m/s vessel. The target metric is the fraction of ideal coherent two-shot power, not a detection rate.

Averaged over both signs of 3 mm heave and TX skew, stationary target power recovered from 33.4% to 96.9% on rock and 95.1% on mud. With an additional 0.1 m/s radial target speed the corrected rock result was only 21.7%. The target phase was evaluated separately from the stationary bed estimate. Bottom locking cannot remove independent target movement. At 1° from boresight, an uncompensated TX path split corresponds to roughly 0.115 m/s under a peak-split estimator. The single-ping search includes geometric delay directly.

## Reproduction

Run from arrays/ with the local virtual environment. The strip trials and speed-train calculations use NumPy. The beam and velocity searches use Metal for complex correlations. All results are simulations.

```sh
python offaxis_control.py
python pursuit_confirm.py
python ping_train.py
python lake_strip.py
python -c 'from lake_strip import run; run(channels=12,clean=True); run(channels=12,clean=True,coincident=True)'
python relock.py
MPLBACKEND=Agg python plot_pursuit.py
OMP_NUM_THREADS=4 python -m unittest
```
