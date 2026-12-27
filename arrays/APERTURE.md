# Vertical receiver study

![Array study](results/aperture.png)

## What crossed 90%

Both 12-row designs cleared 90% at 25 m slant range on 1,024 fresh trials with randomized arrival times. A uses 12 channels per side with a 24 cm along-track bar. B uses 24 per side with a 36 cm bar split in two. Both had 120 mm vertical span. Success requires two estimates, each within 20 cm of its true depth. The scene is a distributed flat bottom and one point 1 m above it at the same range. Every trial counts.

The original estimator at 120 mm reached 87.8% for A and 86.7% for B with 12 rows on held-out centered cells. The new estimator allows independent complex bed amplitudes in each band and one coherent point amplitude across all five. It projects each possible upper return away from each candidate bottom direction, fits the residual, and charges a noise and calibration penalty. Neither angle nor separation is given to the receiver.

With centered arrivals the new estimator reached 97.6% and 97.4%. With a random half-cell offset either way and no delay search, this fell to 82.1% and 82.3%. The final test searches three delays spaced by a third of the reciprocal bandwidth. It raises the noise penalty by log(3) times the normalized subband noise power. Results are from [fresh arrival times](results/aperture_delay.csv) and [the smaller layouts](results/aperture_delay_small.csv).

| Rows | A / B channels per side | A at 25 m | B at 25 m | A at 40 m | B at 40 m |
|---|---|---:|---:|---:|---:|
| 6 | 6 / 12 | 60.4% | 58.8% | 0.5% | 0.3% |
| 8 | 8 / 16 | 88.2% | 86.7% | 2.3% | 1.4% |
| 10 | 10 / 20 | 90.0% | 89.6% | 2.8% | 2.1% |
| 12 | 12 / 24 | 94.4% | 94.9% | 3.9% | 2.9% |

The 10-row intervals straddle 90%. The 12-row 95% Wilson intervals at 25 m are 92.9–95.7% and 93.4–96.1%. Neither 12-row design declared a pair in 1,024 corresponding flat controls. These are simulation sampling intervals only. They exclude model error and selection uncertainty.

At 40 m the 12-row, 160 mm [sensitivity sweep](results/aperture_delay_gain.csv) required roughly 12 dB additional signal-to-noise ratio to put both lower bounds above 90%. This is a hypothetical reduction of additive receiver noise, with all other terms held fixed. It implies about 16 times the signal-to-noise power ratio. No hardware or averaging scheme has been demonstrated to deliver that change. Even at that setting, 3.2% of A and 1.9% of B flat controls produced false pairs at 40 m. Increasing signal level can expose model mismatch. Inspect both distances and flat controls.

## Published reference points

| Product | Verified public information | Scope of comparison |
|---|---|---|
| [Garmin GT56UHD](https://support.garmin.com/en-AU/?faq=EQpLZuadts1JjNvQdSsnHA) | Its 455 kHz SideVü mode spans 425–485 kHz. | Our 60 kHz sweep uses these endpoints. Pulse shape, duration, receivers, noise and processing remain our assumptions. |
| [Lowrance StructureScan 3D](https://www.lowrance.com/products/transducers/structurescan-3d-xdcr-and-module/) | Multibeam imaging displays structure and bottom contours in 3D. | Comparable use case. The product description does not establish the exact receiver layout or a two-target separation rate. |
| [EdgeTech 6205s2 manual, §3.1.1](https://www.edgetech.com/wp-content/uploads/2023/04/0025262_Rev_D.pdf#page=44) | Ten independent longitudinal elements per side at approximately half-wavelength spacing for bathymetry. Separate segmented strings serve side scan and transmit. | The ten-row compact control uses the published spacing rule at our 455 kHz, giving 14.84 mm center-to-center span. The separate side-scan strings are absent. |

The [60 kHz control](results/aperture_60k.csv) holds our 10-row estimator and centered scenes fixed. At 25 m, changing only the vertical geometry from the half-wavelength control to the sparse 120 mm array moved A from 0% to 93.1% and B from 0.3% to 92.7%. These are synthetic control results. The compact array may support other algorithms and different objectives. These numbers do not measure any manufacturer's equipment.

For a physical comparison, run the same marked stationary reflectors and flat controls with each unit on separate synchronized passes to avoid mutual interference. Record water depth, range, target elevations, heading, speed, mounting, settings and repeatability. Blind the scorers. Score both depths only where the unit provides depth for both returns. For image-only units separately score whether two distinguishable targets are visible. Include detection of nonexistent targets and rejected observations. Label inaccessible metrics unavailable.

The prototype uses original code and synthetic returns. Commercial specifications serve as comparison points. No vendor firmware, display art, CAD or recorded returns were imported.

## Reproduction

Use the environment in README.md. All runs below used local MPS, five subbands, 455 kHz center, and 150 kHz bandwidth unless overridden. Span 0 selects half-wavelength spacing. For each other span, select the layout minimizing worst average off-axis power over five frequencies among 256 jittered draws before using scene labels. The 40.5 mm six-row layout is the previous reference. The spacing floor is 1.5 mm. Positions are phase centers, not a manufacturable design. Each additional row assumes an independent receiver with unchanged nominal sensitivity. Bars are vertically thin. Finite element directivity, coupling, multipath, frequency-dependent target scattering and non-flat bathymetry remain untested.

```sh
python aperture.py
python aperture.py --spans 90 120 --seed 5300 --batches 8 --out results/aperture_check.csv
python aperture.py --coherent --spans 90 120 160 --rows 12 10 8 6 --out results/aperture_coherent.csv
run_array_trial() {
    file="$1"
    shift
    python aperture.py --coherent --batches 8 --out "results/aperture_${file}.csv" "$@"
}
run_array_trial validation --spans 120 --rows 12 10 8 6 --seed 5300
run_array_trial dense --spans 0 --rows 10 --seed 5300
run_array_trial 60k --spans 0 120 --rows 10 --seed 5300 --bw 60000
run_array_trial gain --spans 160 --rows 12 --seed 6500 --gain 0 3 6 9 12
run_array_trial jitter --jitter --spans 120 --rows 10 12 --seed 8100
run_array_trial jitter_gain --jitter --spans 160 --rows 12 --seed 8100 --gain 0 9 12
run_array_trial delay --jitter --delay-search --spans 120 --rows 12 10 --seed 9200
run_array_trial delay_small --jitter --delay-search --spans 120 --rows 6 8 --seed 9200
run_array_trial delay_60k --jitter --delay-search --spans 120 --rows 10 12 --seed 9200 --bw 60000
run_array_trial delay_gain --jitter --delay-search --spans 160 --rows 12 --seed 9200 --gain 0 3 6 9 12
python plot_aperture.py
```

Use guard rows for the reported results. Joint rows omit the 35 cm consistency check. Pair percentage on flat scenes measures false declarations. Both percentage is undefined for flat scenes. Noise gains are relative to the same nominal model as the previous experiment. The random gate offset is uniform within half a nominal compressed range cell each way, ±2.5 mm at 150 kHz or ±6.25 mm at 60 kHz. Scores across bandwidths include that change in offset distribution.
