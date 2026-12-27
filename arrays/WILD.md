# What changed the 40 m result?

These are synthetic comparisons. The task is to recover a distributed bed and one point 1 m above it in a **known slant-range cell**, each within 20 cm vertically. False pairs are declarations in paired bed-only cells. They are not a false alarm rate per scan. The point is on the along-track centerline unless specified. A has one 24 cm receive bar per row. B has two 18 cm segments per row. Both use a 10 cm transmitter per side. Burst power is capped at 8 W per transmitter for 1 ms.

## Can we wiggle frequency?

Yes. Integrating instantaneous frequency gives continuous drive phase even when the sweep reverses. The [active sonar study by Hague](https://arxiv.org/abs/1809.11009) describes why regular sinusoidal FM creates range ambiguities and investigates breaking that periodicity. Our accelerating sine is one simple example, not a reproduction of the paper's optimization.

![Commanded frequency and simulated point echo](results/waves.png)

At three cycles in 1 ms the same pattern repeats every third of a millisecond. At 1,500 m/s that is 25 cm in two-way ranging. The repeated pulse overlaps itself at that lag, creating a second peak only 3.6 dB down. Even an isolated reflector can appear twice.

| Pattern | Static ghost dB | Worst ghost dB with motion | Width mm | A both % | B both % | B false % |
|---|---:|---:|---:|---:|---:|---:|
| Linear | −17.0 | −16.8 | 4.54 | 85.4 | 93.8 | 1.56 |
| Up then down | −17.3 | −8.9 | 4.55 | 84.0 | 93.5 | 1.86 |
| Three sine cycles | −3.6 | ~0 | 3.46 | 76.9 | 88.3 | 6.05 |
| Accelerating sine | −10.7 | −1.9 | 3.59 | 78.2 | 90.0 | 4.10 |
| Seven hops | −2.9 | ~0 | 3.95 | 75.6 | 85.4 | 12.21 |
| Mild tangent | −19.1 | −18.2 | 4.86 | 85.2 | 94.0 | 1.46 |
| Response-shaped | −21.5 | −19.2 | 5.09 | 84.7 | 93.7 | 1.37 |

The first three metrics use B's simulated point response. Ghost means the strongest peak outside ±1 cm of the strongest echo. More negative is better. Width is the full half-power width. Doppler can shift the strongest echo itself, so also check bias in [dense results](results/waves_dense.csv). The response-shaped sweep reduced static sidelobes by 4.5 dB while widening the main echo 12%. Its maximum range bias was 5.13 mm versus 4.39 mm for linear.

[Waveform search](results/waves.csv) includes 196 entries per design including a repeated linear control. The model applies electrical loading and the complex 1-D transducer response to a sampled 380–530 kHz command with a ±160 kHz baseband filter. Screening used five radial speeds, minimizing worst ghost subject to 8 mJ within 0.01 mJ, width ≤6 mm, loss <1.5 dB and bias ≤6 mm. Selected examples were retested at 61 speeds from −1.5 to +1.5 m/s with a stationary matched filter and a time-scaled echo, holding the channel fixed. The winner spends time according to a half-pedestal cosine spectral density divided by modeled channel power gain, with 2.5% ramps on each end. Both ramp and sweep shape change relative to linear.

[GPU pair scores](results/wave_trials.csv) use 1,024 new cells per condition, 12 rows over 160 mm, the all-ceramic pair below and 6 dB extra loss. These use five disjoint matched frequency windows, including edge spill, with exact sampled zero-Doppler delay envelopes and approximate band-center element patterns. This differs from the five time slices of the other trials. Target radial motion was tested separately in the point response. The decoder uses the same fixed rule for all waves. Tenths of a percentage point are inconclusive.

## Hardware and software

- [Independent TX/RX sweep](results/wild_stacks.csv) evaluated 312 × 312 stack pairings per design over 151 frequencies. It picked the highest minimum SNR per material combination with ideal 2× voltage transformation. The two original controls use direct drive. P means PZT and C means 1–3 composite, transmit first. The PP pair uses 4.4 mm with a filled layer for TX and 4.8 mm with epoxy for RX, both lightly backed. Its modeled band floor is within 0.13 dB of PC. The model does not establish a manufacturing tolerance that fine.
- [Screen](results/wild_screen.csv) crossed six stacks per design with 14 geometries including close pairs, edge clusters and a sparse ruler. A fifteenth geometry failed the 3.5 mm pitch filter. Each had 256 cells and 250 threshold settings plus a baseline. The score averages both-correct rates at −45, −55 and −60 dB target strengths and penalizes each false percentage point above 1.5 by ten points. This is a search preference, not a guaranteed ceiling.
- [Fresh validation](results/wild_validation.csv) used 2,048 cells per case. With B, PP and 12 rows, dropping the rule that rejects bed shifts over 35 cm raised strong-target recovery from 31.9% to 97.6% with 1.46% false pairs either way. A rose from 56.7% to 97.4%. A bright upper echo can dominate the single-return estimate. The tuned rule was slightly worse than simply dropping the veto on B. Production defaults remain unchanged.
- [Retuned heads](results/roam_screen.csv) tested 101 configurations each for A and B over 250–900 kHz with tilted arrays and 2–9 mm transmitters. The [bat beamwidth experiment](https://pubmed.ncbi.nlm.nih.gov/20643943/) motivated trying frequency and aperture together. Plate and matching thicknesses scale inversely with center frequency, skin stays fixed. This requires different hardware. Bandwidths, height, mounting angle, layout and materials vary. The decoder uses the estimated energy left after the best single return as part of its threshold. Results use fixed target strength across frequency.
- [Retuned validation](results/roam_validation.csv) used 1,024 fresh cells. The 8-row B ceramic head over 120 mm with 5 mm TX at 20° reached 91.9% at −55 dB with 1 false pair in 1,024 controls. That fell to 83.7% at 9 dB loss and 61.7% with the target 18 cm off the along-track centerline. B needs 16 receiver channels here. A with the same settings reached 81.4%.

## Isolating the tall transmitter effect

The [16-way comparison per design](results/roam_factorial.csv) used another 1,024 cells per condition and crossed two retuned bands (395/130 and 455/150 kHz center/width), two transmitter heights, two mount angles and PP vs CC. The 12-row, 160 mm setup, 8 W drive, 6 dB additional loss and decision rule stayed fixed.

| Design and ceramic configuration | −55 dB both % | −60 dB both % | False % |
|---|---:|---:|---:|
| A 395 kHz, 15°, 3.5 mm | 84.4 | 17.4 | 0.78 |
| A 395 kHz, 15°, 9 mm | 84.0 | 32.4 | 0.88 |
| B 395 kHz, 15°, 3.5 mm | 92.3 | 44.4 | 1.27 |
| B 395 kHz, 15°, 9 mm | 92.0 | 57.0 | 1.66 |
| B 455 kHz, 15°, 3.5 mm | 93.8 | 49.9 | 2.44 |
| B 455 kHz, 15°, 9 mm | 88.3 | 59.5 | 2.93 |

Height delivered the weak-target gain. The lower band helped preserve nominal recovery with the taller element. With the tall B at 395 kHz and 15°, composite scored 91.8% nominal and 56.7% weak, effectively tied with ceramic. Check off-axis response and higher loss before choosing a plate.

## Reproduction and limits

Run the following from arrays/ with NumPy, PyTorch and Matplotlib. The paired trials here used Apple Metal. Spectral searches and pulse compression used NumPy.

```sh
python wild.py
python roam.py
python waves.py
python wave_trials.py
python plot_waves.py
OMP_NUM_THREADS=4 python -m unittest
```

Each 128 cells share a hardware draw. Validation uses fresh seeds, but the scene family is the same. The simulations assume successful phase calibration, a flat distributed bed, one point and imperfect channels. They omit multipath, real fish scattering, lateral plate modes, transformer losses and acquisition across a full range scan. No cost or buildability advantage is measured. A calibrated tank impulse response would be the first check on the predicted spectral differences.
