# Lake3D • first array comparison

The first experiment asks whether segmentation buys enough single-ping performance to justify extra channels. A has one long receive bar per vertical row. B splits each row into two or three independently focused segments. All channel counts are **per side**. Double them for simultaneous two-sided reception.

![Simulated mapping and imaging results](results/comparison.png)

## Findings at 20 m slant range

Each row uses the same 10 cm transmitter, 455 kHz carrier, 1.5 m/s transit and 0.85 coherence cutoff. Depth statistics are from 1,024 synthetic range cells per condition. The last two columns count rejected cells as failures. Beam width is the contiguous half-power interval around broadside for an isolated point. It does not measure two-target separability.

| Layout | RX length | RX channels | Width | Flat bed kept | Flat bed RMSE among kept | Flat bed kept within 20 cm / all | With competing echo, kept within 20 cm / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 1×6 | 24 cm | 6 | 22.95 cm | 92.4% | 5.7 cm | 91.5% | 45.4% |
| B 2×6 | 36 cm | 12 | 16.60 cm | 87.5% | 19.8 cm | 87.0% | 35.9% |
| B 3×4 | 48 cm | 12 | 13.75 cm | 87.8% | 61.8 cm | 76.1% | 23.3% |

The 24 cm B 2×6 control kept 92.7% with 5.8 cm RMSE. Most of the imaging gain above comes from length. Compare equal lengths in [profiles](results/profiles.csv). In the flat bed test a single bad angle can dominate RMSE. B 2×6 at 36 cm has one error over 1 m among 896 retained cells. Inspect tail rates alongside medians. A's 24 cm unfiltered flat bed RMSE was 58 cm. The cutoff was explored on these data and needs independent validation. At 40 m even A kept only 29% on flat bottom. These are conditional model results.

## Reproduce

Run from arrays/. Python 3.12, PyTorch 2.16.0 and NumPy 2.5.5 were used. The scripts select CUDA, then Metal, then CPU. The server used CPU PyTorch plus a separate Vulkan compute shader for array screening.

```sh
uv venv --python 3.12
uv pip install torch==2.16.0 numpy==2.5.5 matplotlib==3.11.2
python -m unittest -v
python lake3d.py --trials 2048 --seed 42
python bottom.py
python plot.py
# Independent seed, run on a Linux server in the original experiment
OMP_NUM_THREADS=4 python lake3d.py --device cpu --trials 2048 --seed 749 --out holdout
cp holdout/scores.csv results/holdout.csv
```

The archived [scores](results/scores.csv) took 17.36 s on M3 Pro and the [second seed](results/holdout.csv) took 55.24 s on four Linux CPU threads. Timings exclude interpreter startup. These are offline simulation times. Small numerical differences between backends can change the selected angle, especially with ambiguous uniform arrays.

Optional discrete GPU search: install wgpu==0.33.0 with uv pip and run python optimize.py. This regenerates arrays.json. A Radeon GPU screened 8,192 draws each for four and six rows with 512 direction cosine offsets per draw. Each suffix gives row count and a power cap for offsets 0.125–1.0. Among qualifying candidates the script maximizes RMS spacing about the centroid. It checks the first 16 patterns of each size against NumPy. This heuristic can miss better layouts. The 0.4 choices have row centers in mm of [0, 2.5, 12.5, 18.25] and [0, 6.75, 13, 21.5, 31, 40.5]. Dense controls use half wavelengths. Uniform controls span 18 or 40 mm.

## Model and limits

- lake3d.echoes accepts 3-D coordinates, complex reflectivities and a known range gate. It returns one complex sample per RX channel after idealized pulse compression. A 60 kHz rectangular spectrum gives a sinc envelope evaluated at the center path. Carrier phase uses separate along-track and vertical path differences, with 96 quadrature samples along each bar. This separable approximation omits cross terms and treats rows as vertically thin. TX and RX move around the ping midpoint using a constant speed and nominal travel time.
- The receiver scans 2–60 degrees in 0.02 degree steps with spherical vertical steering and range-dependent along-track weights. Coherence is the fraction of focused row energy explained by the best single angle. A strong incorrect return can pass.
- Independent complex Gaussian noise assumes 25 dB reference point SNR at 20 m before aperture losses. Pressure scales as inverse TX distance times inverse RX distance. Noise amplitude scales with the square root of segment count to avoid free SNR from splitting bars. The same unsegmented reference applies to every length. This is an assumption about sensitivity, not a calibrated link budget.
- The main sweep uses a broadside point at 6–48 degrees depression. Clean includes receiver noise. Drift adds 0.1 degree RMS roll error and 3 degree RMS channel phase error. Clutter adds eight weaker scatterers at 0.35 combined RMS amplitude. Fast changes several variables together, including speed, clutter and errors. Shared scene seeds pair the designs. Ping spacing assumes zero dead time and maximum range equal to the row's slant range.
- [Bottom trials](results/bottom.csv) use 64 random-phase points per flat range cell, 8–35 degrees depression, residual roll and channel phase errors, and seeds 800–807. The optional echo sits 1 m above bottom at the same slant range with amplitude 0.15 relative to pre-filter bed RMS. It is a competing scatterer, not a fish model.
- No raw waveform, full lake mesh, occlusion, surface/bottom multipath, absorption, element coupling, motion history, real fish, autonomous range picking or commercial baseline has been validated. Range is measured from the sonar. Reported retention is per simulated cell, not lake area.

The next test should compare single-angle estimation against a two-return model on independent sloped beds with surface paths, then score at matched retention. Repeat with subband steering and measured channel response before selecting hardware.

## Second experiment • wideband CHIRP and two echoes

![Wideband test](results/chirp.png)

Run these commands from arrays/ after installing the dependencies above.

```sh
python chirp.py
python chirp.py --seed 1900 --cases extended flat --out results/chirp_holdout.csv
python chirp.py --seed 3200 --guard --cases same extended flat --out results/chirp_guard.csv
python plot_chirp.py
```

Each run uses 8 batches of 128 independent cells per range. A, B and B3 denote the 24 cm 1×6, 36 cm 2×6 and 48 cm 3×4 layouts above. Local runs use PyTorch on the M3 Pro for echo integration, focusing, and evaluating 233 single angles and all 27,028 pairs per cell. NumPy builds the projector tables. The offline exhaustive search has no demonstrated real-time implementation.

### How to read the scores

- [Original scenes](results/chirp.csv) use seeds 800–807. Flat and same reproduce the first benchmark with no competitor and a point 1 m above the bottom at identical slant range respectively. Mixed randomizes the offset above the bed from 0.4 to 1.35 m (subject to a 0.2 m minimum depth), the range offset within ±6 mm and amplitude from 0.075 to 0.225. The target is a synthetic reflector.
- [Fresh scenes](results/chirp_holdout.csv) use seeds 1900–1907. Extended adds four neighboring cells to mixed for 320 bed points across 12.5 cm slant range. Each subband has a wider range response than the whole pulse. On flat beds this pooling helps depth estimation. Expect a different tradeoff on a slope or at a ledge.
- [Fallback check](results/chirp_guard.csv) uses seeds 3200–3207. The guard reverts to one angle and suppresses the second if the joint solution moves the bottom by more than 35 cm. It limits jumps but can miss a legitimate correction. The threshold is an exploratory choice.
- All trials are counted in success_pct. A rejected cell is a miss. The all rows keep every prediction, 90% keeps the highest scoring 922 of 1,024 per range and method, and gate uses a score of at least 0.85. Scores differ across methods, so use all or 90% for matched retention. The old 45.4% A and 35.9% B figures used gate. Without rejection their original same-range success was 57.3% and 52.5%.
- pair_pct is the fraction of all cells labeled as pairs before retention. On flat scenes this is the false pair rate. both_pct requires both depths within 20 cm and the decision retained. over_1m_pct counts retained bottom errors over 1 m divided by all trials. RMSE and percentiles use retained absolute bottom errors only. delta_all_pp compares success to unfiltered legacy, even for filtered rows. half95_pp is an approximate paired normal 95% half-width in percentage points for that difference, conditional on simulated scenes. Zero observed errors do not imply a zero population rate.

### Signal model

The legacy branch runs the original simulator unchanged. The new branches model a rectangular 1 ms linear frequency sweep centered at 455 kHz, spanning either 425–485 or 380–530 kHz. Each channel gets a separate travel time including vertical path difference. The analytic matched filter integrates a delayed chirp over five disjoint time windows. Along-track aperture weights and phase steering use each window's center frequency. A unit test compares the integral against directly sampled complex waveforms. The model assumes a flat transducer response, fixed reflectivities, constant geometry within the pulse and white receiver noise. It has no full ADC time series, measured frequency response, water absorption, multipath or Doppler within the pulse.

Each method uses the same total pulse energy. Each normalized window has five times the full-pulse thermal noise power. After unit-norm along-track focusing, receiver noise is scaled to a common level across segment counts before model selection. The single-window control (1) averages the five complex outputs before vertical processing at 455 kHz. The five-window method (5) retains frequency-dependent steering. It fits independent complex amplitudes in each band at shared directions, pooling power across bands. That uses spectral diversity and sacrifices range localization. The improvement over legacy includes the changed forward model, so compare 1 and 5 at fixed bandwidth to isolate the processing effect.

One fits the strongest single direction. Joint compares that fit with a two-direction least-squares projection and charges a penalty for a second direction based on reference noise and 1.5% of received energy. The larger depression angle is assumed to be the bed. No target height or correct angle is passed to the estimator. The search covers 2–60° in 0.25° increments (legacy uses 0.02°). The number of returns is limited to two. Two resolved angles alone cannot identify a fish.

### Decision from the fresh fallback run

At 20 m in the same-range case (all 1,024 trials per design), A went from 57.8% to 98.1% bottom success and B went from 49.8% to 97.4%. Five windows with just one angle already yielded 96.7% and 95.7%. Joint fitting with fallback located both depths in 72.1% and 65.1%. A CPU check on Linux of the 150 kHz fallback agreed with Metal within 0.1 percentage point on both measures at 20 m. At 25 m both-depth success fell to 7.5% and 5.3%. For the 48 cm 3×4 design it was already below 1% at 20 m.

Prioritize six vertical rows. Before committing to 150 kHz, test propagation loss, realistic passband and phase mismatch, and independent bed slopes with surface reflections. In the extended case the 60 kHz sweep can give better bottom estimates by including more bed energy. A clean flat surface favors this approach.

## Third experiment

See the [vertical aperture sweep and commercial reference checks](APERTURE.md) for 25 and 40 m results.

## Fourth experiment

See the [acoustic budget, array model and cost comparison](LINK_BUDGET.md) for the physical assumptions and 40 m trials.

## Transducer study

See [the stack model and cost study](TRANSDUCERS.md), including connections to the independent mapping and stationary-sonar trials.

### Exploratory search at 40 m

[Waveforms, retuned heads, asymmetric stacks and detector trials](WILD.md) includes matched-filter plots, held-out two-return scores and failure cases.

[Simultaneous transmitters and adaptive sonar](SIMULTANEOUS.md) compares multiple bands, opposing codes, sequential drive, passive optics, synthetic apertures and motion at equal burst energy for the imaging trials.

[Off-axis recovery, irregular pings, and continuous-bottom trials](PURSUIT.md) separates known-cell beam searches from unknown-range detection and heave correction.

[HDR acoustic flashes](FLASH.md) tests intensity, frequency and the direction of a transmit cancellation minimum against a same-range rock.

See [programmable arrays and adaptive HDR](ADAPTIVE.md) for the 40 m rough-rock tests and per-channel replay.

[Five-ping rough-boulder tests](FAN.md) compare independent channels, virtual transmit positions, motion tracking and learned beam weights at 40 m.
