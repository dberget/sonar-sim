# One rotating ping for separation and artifact suppression

[Still comparison](results/joint468.png) · [Wide sweep](results/oneping468.csv) · [Forward sweep](results/oneping468_forward.csv) · [Wide trials](results/blind468.csv) · [Forward trials](results/blind468_forward.csv)

## What changed

One programmed transmit fan illuminates each frame. There is no separate focused ping per look direction, ideal sector isolation, temporal averaging or display mask. The raw simulated lake echoes, including the bottom, feed both the overview and a high-resolution bearing estimator. All processing runs on the local CPU.

The center-line configuration needs 156 simultaneous receiver paths. The three-line comparison uses 468 for the overview. Both extract detail from the center 156, so the comparison measures the extra strips' value for the overview only. Each receive line has 124 mm active length and 0.795 mm pitch. The outer lines use ±2° crossing and 2 mm offsets as a mathematical comparison. Packaging overlapping lines is unresolved. A single center line could use transmit/receive switching with the active elements or a nearby dedicated projector. The model uses coincident centers.

## Hardware assumptions and timing

* A 156-element, 124 mm projector uses 32 phase steps and equal drive at 1.04 MHz. A quadratic phase law forms the wide fan. The second law allocates 65% of the aperture to an extra forward concentration, with the remaining 35% spanning the fan. Total power is held fixed. The solver integrates a baffled rectangular element pattern over the hemisphere and uses a Fresnel phase correction in the lake. Receive paths use spherical distances to moving elements.
* The [previous budget](LINK_BUDGET.md) supplies the ambient and electronics model, 15% conversion efficiency, 2 dB installation loss and 15 °C freshwater absorption. Loaded sensitivity of −197 dB re 1 V/µPa is an optimistic proxy from a different geometry. Assumed burst power is 300 W electrical, 1.92 W per element, 1.8 ms per shot, 2.7% duty, 8.1 W average. No measured projector or drive limits are available. The model assigns a 0.025 scatterer −35 dB target strength. Bed and fish amplitudes remain synthetic.
* One ping every 66.67 ms at 10 RPM advances 4° between frames. The head moves 2.47° during a 100 ft echo. The 46 m two-way time plus the pulse consumes 63.96 ms, leaving 2.70 ms before the next firing. Acquisition and processing must overlap. The 1.8 ms pulse alone implies a 1.33 m blind distance for a switched head, before ringdown. Ignore the first 2 m for near-field performance. The model assumes no previous-ping interference.
* Each channel supplies 59.2 ksample/s complex baseband with 12-bit I and Q, about 27.7 MB/s packed for 156 or 83.1 MB/s for 468. Range gain precedes quantization. Residual gain/phase errors are 0.1 dB and 0.8° RMS. This needs calibration. A 70 µs standard-deviation Gaussian compressed envelope represents the pulse. The code models equivalent post-compression noise and omits raw ADC sampling, waveform sidelobes, code distortion, correlated noise, within-pulse Doppler, bubbles, multipath, switching and thermal behavior.

## How to read the tests

The main image uses tapered delay-and-sum beamforming and an explicit coherence weight min(1, 500 × coherent power / mean element power). This attenuates highly incoherent echoes anywhere in the image. The streak metric is the brightest sample 9.2–18.8 ft ahead and 0–5 ft deep with unchanged −67 dB display floor. Its units are relative display dB.

For detail, the processor selects the two strongest separated range bins per 3 m interval between 10 and 46 m using 2°–10° downward returns. Up to 24 cells per ping get a forward/backward spatially smoothed MUSIC spectrum with 100-element subarrays. The pseudospectrum estimates bearings. Its peak-to-valley ratio is not calibrated acoustic power or a full-frame optical resolution measurement.

The randomized fast replay reruns selection within the 28–31 m block. Two equal coherent points at 30.48 m have independent random phases, 35.56 cm separation on an elevation arc, center elevation 4°–8°, azimuth ±6°. Each strength uses 40 draws over each of 11 rotating lake pings. The classifier requires two peaks above a score threshold of 10, a 3 dB valley, separation within 7 cm, midpoint within 0.45° and range within 10 cm. The false split check accepts any 20–60 cm pair with a 3 dB dip in either selected bin. Controls test this block only. Results share lake and calibration draws and do not measure field false alarms per frame. Azimuth shifts the apparent elevation. The rates do not apply over the entire revolution.

## Reproduce

Run with the project Python environment and C++17 compiler from arrays/. Cache files are under the system temporary directory. Timings cover the scan and detail extraction from already demodulated, pulse-compressed data, excluding propagation simulation, ADC, data movement to the processor and display.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for mode in 0 1; do
    export SONAR_FORWARD=$mode
    python ping468.py
    python runlive468.py
    python blind468.py
done
unset SONAR_FORWARD
python summary468.py
python -m unittest
```

## Recorded results on Apple M3 Pro

| 156 receiver paths | Wide | Forward-biased |
|---|---:|---:|
| Correct at −30 dB | 410/440 | 410/440 |
| Correct at −35 dB | 413/440 | 410/440 |
| Correct at −40 dB | 375/440 | 366/440 |
| Correct at −45 dB | 188/440 | 263/440 |
| Correct at −55 dB | 1/440 | 34/440 |
| Empty / single false splits | 0/440 each | 0/440 each |
| Brightest streak window across 11 pings | −80.2 dB | −84.1 dB |
| Point at 4.1 m and 3° alone / with bed | −46.41 / −48.29 dB | −39.48 / −39.44 dB |
| Mean near bed peak | −22.43 dB | −25.48 dB |
| Median / 95th percentile processing over 44 calls | 19.1 / 19.6 ms | 22.6 / 24.5 ms |

With all 468 paths in the overview, the peak streak window dropped to −92.9 and −94.1 dB. The 95th percentile times rose to 32.1 and 31.7 ms. The additional strips did not participate in precision estimation. All simulated ADC runs in the rotating sweep reported zero clipping. The near-field amplitude control is a separate center-ping replay. No measured pressure or receiver recordings were available to calibrate these estimates.
