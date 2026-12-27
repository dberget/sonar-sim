# Rotating forward sonar with 468 simulated receivers

[Watch the sweep](results/spin468.mp4) · [Center ping](results/spin468.png) · [Face projection](results/layout468.png) · [Point and pair measurements](results/bench468.csv)

The movie covers −20° to +20° at 10 RPM. Each of the 11 images is a separate simulated ping at 15 pings/s, held for 10× slow motion. The cyan line marks 40 m forward. The lower view enlarges the same returns. The bright near-surface streak around 14 ft forward appears to be an imaging artifact. Its origin is unresolved.

## What is known and what was assumed

The [brochure on page 5](https://manuals.plus/m/c5326c5f30b14dee566b3b19a61fc5ad92175fedf4db45c71e1e9b20091c5bc4.pdf#page=5) is the basis for three 156-element lines, the X arrangement and 146 mm dimension. [Garmin's product specifications](https://www.garmin.com.hk/products/onthewater/livescope-plus-lvs34/) supply the 530–1100 kHz band, 500 W rating, 20° × 135° coverage and 14 in at 100 ft comparison. The [recording](https://www.youtube.com/watch?v=tprTu07KvJg&t=337s) is a visual reference only.

* Each simulated line spans 146 mm at 0.936 mm pitch. The face points down 45°. The lines cross at −8°, 0° and +8° in projection with 2 mm between planes. Those angles, offsets, active length and the availability of 468 independent receiver channels are assumptions.
* A broad center transmitter illuminates the scene. A Gaussian lateral fan gives 20° combined half-power width at rest. The underwater display extends to 112.5° down from forward. The C++ solver computes spherical paths to every element, refining its position during echo travel at 1480 m/s. The movie focuses halfway between transmit and receive headings at each range.
* Each channel has 8192 complex samples at 118.4 kHz per band. Five equally spaced center frequencies use Gaussian compressed pulses. Receivers sum coherently within each band, then powers are averaged. Simulated gain and phase errors have 0.4 dB and 3° standard deviations. Noise and display gain are illustrative. The 500 W value normalizes amplitude and cannot establish absolute range or sensitivity.
* Fish move between pings over a synthetic bed. The boat is stationary. No within-pulse target motion, multipath, measured transducer response or proprietary processing is included.

## How much does rotation matter?

The separate noise-free bench uses a point 6° below horizontal on the transmit heading at 40 m slant range. Its echo takes 54.05 ms. Width is the full half-power arc in elevation. The pair test adds powers for two equal incoherent points 1 m apart at equal range. Dip measures the valley below the weaker peak on opposite sides of the true midpoint. We use 3 dB as a working separation threshold.

| RPM | Heading used for focus | Turn during echo | Width | Peak shift | Pair dip |
|---:|---|---:|---:|---:|---:|
| 0 | Fixed | 0° | 57.2 cm | 0 cm | 5.72 dB |
| 10 | Midway | 3.24° | 62.4 cm | 4.4 cm | 4.65 dB |
| 10 | Transmit | 3.24° | 57.2 cm | 0 cm | 5.72 dB |
| 20 | Midway | 6.49° | 83.4 cm | 17.2 cm | 1.39 dB |
| 20 | Transmit | 6.49° | 57.4 cm | 0 cm | 5.72 dB |

Both steering methods account for moving receivers. Transmit steering benefits from knowing the target bearing in this test. Applying it to an entire scene could degrade other bearings. These are point responses, so no detection probability follows from the table.

At 100 ft with the head stationary, 14 in of equal-range separation at 6° gave zero dip. Hypothetical matched transmit and receive focusing gave 1.02 dB at 6° and 3.02 dB at 45°. The latter is a different viewing angle and uses a focused transmission absent from the movie. The published figure does not establish an equivalent test geometry or criterion.

## Reproduce from arrays/

Use the project Python environment, a C++17 compiler and ffmpeg. This run used local CPU threads. Change the cache directory in spin468.py before rerunning with modified model parameters, since existing pings in the temporary sonar468_spin_v2 folder are reused.

```sh
python elements468.py
python bench468.py
python spin468.py
python show468.py
python -m unittest
```

## Follow-up experiment on separation and the surface streak

[Before and after](results/compare468.png) · [Two-sector movie](results/split468.mp4) · [Geometry sweep](results/sweep468.csv) · [Sampled pair checks](results/verify468.csv) · [Shorter arrays](results/compact468.csv) · [Streak measurements](results/ghost468.csv) · [Focused gate](results/ghostfocus468.csv)

The original streak can be reproduced using the bottom alone. The 1100 kHz band dominates. Reducing pitch from 0.936 to 0.795 mm while using ±2° cuts the peak in the center-ping streak region to −61.2 dB, compared with −38.0 dB for the original ±8° geometry. This behavior is consistent with a grating lobe. The two-sector experiment below uses the original geometry.

### Separation

The first sweep covered 4,032 combinations. Each line has 156 elements. The outer lines tilt by ±0, 2, 4, 6, 8, 12 or 16 degrees, spaced 0.5, 2, 5 or 10 mm from the center plane. Lengths were 124, 136 and 146 mm. Four transmit settings, three receive weights and four frequency selections complete the grid. Its ideal point test assumes equal band strengths. No five-band combination reached 3 dB. Changing transmit focusing and frequency mattered more than plane spacing.

The second check uses individually sampled receiver echoes with attenuation, gain errors and noise, multiplied by the spherical transmit response at each look direction. Two equal incoherent points are 35.56 cm apart at 30.48 m slant range, centered 6° below horizontal. A focus scan requires separate looks or equivalent waveform processing. Its achievable frame rate is unknown. The lake movie uses a separate broad-sector mode.

For the 146 mm layout with 2 mm gaps, focus on both transmit and receive at 957.5 and 1100 kHz. Weight the transmit elements by (1 − 0.8 cos(2πu))/√1.32 for fractional position u from −0.5 to 0.5. This puts more drive at the ends and costs 1.21 dB in peak power at equal total drive. Per-element power limits are untested. Receive weights stay uniform.

| Outer tilt | Stationary on axis | 10 RPM on transmit bearing | Stationary 5° off axis |
|---|---:|---:|---:|
| ±8° | 4.82 dB | 4.56 dB | wrong peaks |
| ±4° | 4.91 dB | 4.85 dB | 2.11 dB |
| ±2° | 4.93 dB | 4.93 dB | 4.28 dB |

These are fine-grid dips. The ±2° layout also cleared 3.4 dB across all five tested conditions when resampled at 0.15° with 30 grid offsets. The ±8° layout reported a deceptive 10.36 dB at 5° with peaks 50.4 cm apart and a strong false response to one point. Check peak positions as well as dip. The narrower crossing sacrifices lateral aperture. The model has no multipath or statistical detection trials. It does not establish equivalence to Garmin's test.

### Removing the streak

The movie assumes two independently decodable transmit sectors with 40 dB rejection outside each sector and a smooth constant-power overlap from 30° to 60° below horizontal. Receive powers are blended with matching weights. The brightest return in the 9.2–18.8 ft forward, 0–5 ft deep window dropped from −35.6 to −75.6 dB across 11 pings, below the −67 dB display floor. No display mask was applied. A synthetic point inserted at 4.1 m and 3° measured −34.36 dB alone and −34.39 dB with the bed. These values are relative simulation levels.

Achieving that isolation is an open hardware and waveform question. In a separate continuous-time, noise-free check at that single gate, a conventional focused transmit array at 1100 kHz reduced the original ±8° bed response by 17.8 dB. Edge weighting reduced it by 23.4 dB. Neither provided the assumed 40 dB. This gate check uses center arrival rotation and narrowband transmit steering, without a full two-way envelope simulation.

Run these after the original spin468.py from the same environment. The plot and video use the same display gain as the baseline.

```sh
for script in sweep468 verify468 bands468 sector468 ghostfocus468 compact468 compare468; do
    python "$script.py" || exit 1
done
python -m unittest
```
