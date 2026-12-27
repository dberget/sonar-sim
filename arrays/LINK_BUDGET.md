# Can a small array separate a target from the bed at 40 m?

The reference calculation supports a **one-sided A experiment**. It does not establish a $300 production cost or dependable 40 m performance on fish. The acoustic sensitivities, ambient noise, target strength and electroacoustic efficiency below are design assumptions. No sample of either custom piezo array has been characterized.

![Paired 40 m trials](results/link.png)

## Results to design around

All 40 m trials use 12 vertical rows spanning 160 mm. A has one 240 mm receive bar per row, B has two 180 mm sections per row. Each has a 100 mm transmitter. Both use a 1 ms CHIRP from 380 to 530 kHz unless specified. The simulated point is 1 m above a distributed, horizontal bed at identical slant range. The coherent solver searches three delays and all direction pairs. Both depths must be within 20 cm. Every rejection is a miss.

| Electrical W during pulse, per side | A both correct | A false pair | B both correct | B false pair |
|---:|---:|---:|---:|---:|
| 40 | 88.2% | 1.4% | 93.4% | 1.2% |
| 60 | 90.9% | 2.3% | 94.3% | 2.4% |
| 80 | 92.2% | 2.8% | 94.8% | 3.1% |
| 120 | 93.1% | 4.1% | 95.1% | 4.8% |

[Replication](results/link_repeat.csv) used 32 array draws with 128 scenes each plus matched empty controls. Only 32 simulated devices are independent hardware draws. CSV Wilson intervals treat cells as independent, so use them for descriptive precision only. These percentages are per cell, not per frame. Even a few percent false pairs would be conspicuous across a full scan. A field product needs spatial or temporal verification.

- [Reference sweep](results/link_40.csv) uses −55 dB target strength for the middle case and varies target strength independently of the bed. At 80 W and −65 dB, success was 2.0% A and 8.2% B. At −45 dB the 35 cm consistency guard can mistake the stronger upper return for the bed. [Turning off that guard](results/link_no_guard.csv) raised strong-target success at 80 W from 54.7% to 97.3% A and 30.0% to 97.4% B. No claim that removing it is generally safe.
- [Combined stress](results/link_stress.csv) changes 15 to 5 °C, 35 to 45 dB noise density, 15% to 8% conversion, loaded sensitivity down 3 dB, and each passband from 120 to 80 kHz. At 80 W both depths were recovered in 0.6% A and 5.7% B. This is a sensitivity bound, not an observed frequency of lake conditions.
- [Narrow sweep](results/link_40_60k.csv) spans 425–485 kHz. It captures more energy in the assumed resonance, but at 80 W false pairs rose to 13.5% A and 15.6% B. [25 m control](results/link_25.csv) uses the 120 mm span. Both exceed 99% at 20 W on the middle target under reference assumptions.

## Acoustic accounting

Use the active [sonar equation](https://dosits.org/science/advanced-topics/sonar-equation/) with the [1 W isotropic source reference](https://dosits.org/galleries/technology-gallery/basic-technology/projector-sound-source/) and the [Francois–Garrison pure-water term](https://www.pmel.noaa.gov/pubs/PDF/plim2635/plim2635.pdf#page=45) near the surface from 0 through 20 °C. No seawater relaxation terms. This excludes suspended matter, bubbles and boundary reflections.

| Center frequency reference, 40 m | A | B |
|---|---:|---:|
| Electrical burst power | 20 W | 20 W |
| Estimated source level at 1 m | 199.0 dB | 199.0 dB |
| Round-trip spreading, absorption, installation | 64.1 + 4.3 + 2 dB | same |
| Target strength | −55 dB | −55 dB |
| Received level per element before pattern | 73.7 dB | 73.7 dB |
| Assumed loaded receive sensitivity in dB re 1 V/µPa | −197 | −199 |
| Combined input noise density in dB re 1 µPa²/Hz | 36.9 | 37.7 |
| Isolated matched-filter SNR per element | 6.74 dB | 5.92 dB |
| Difference from previous normalized reference | +10.26 dB | +9.44 dB |
| Center-frequency W for +9 / +12 dB | 15 / 30 | 18 / 36 |

Pressure levels are dB re 1 µPa. Source level uses 170.8 + 10 log10(electrical watts × 0.15) + DI. DI approximates 10 log10(4π × effective area / wavelength²), assuming 55% aperture efficiency and 100 × 3.5 mm TX. Effective area, radiation efficiency and actual drive loading need separate measurement. The [MSI side-scan data sheet](https://www.msitransducers.com/uploads/MSI_SideScan_Fact_Sheet.pdf) gives a 500 kHz commercial example with a roughly 300 × 3.6 mm aperture. Its published output and response do not transfer directly to these smaller bars.

Noise combines a one-sided 35 dB ambient PSD at the element with 5.5 nV/√Hz analog noise, Johnson noise of 300 Ω real impedance and a nominal 70 dB ADC at 3.3 Vpp, 3 MS/s, 60 dB analog gain. Use received level minus noise PSD plus 10 log10(pulse seconds). No second bandwidth or array processing gain is added. The old reference is 25 + 20 log10(0.15) − 40 log10(40/20) = −3.52 dB. It was a synthetic point amplitude. Assigning −55 dB to it sets the equivalent unfiltered bed RMS at −38.52 dB. No fish species or sediment class has been calibrated. B has two independent channel noise samples per row, with its own assumed sensitivity per segment. The simulator cancels the old square-root segment noise convention before focusing to avoid charging that loss twice.

Compared with the reference, cooling to 5 °C costs 2.1 dB. Raising ambient noise density by 10 dB costs 8.3 dB A or 7.6 dB B. Reducing amplifier noise alone to 0.75 nV/√Hz buys just 1.6 or 2.2 dB. This is why the electronics upgrade alone does not recover 9–12 dB.

### What the array model adds

The GPU applies TX and RX vertical sinc patterns with 3.5 and 3 mm active heights, spherical along-track aperture integration, five frequency-dependent attenuation terms and two cascaded resonant magnitude responses. Each one-way −3 dB width is 120 kHz. Combined level is down about 6 dB at ±60 kHz before absorption. This and off-axis losses explain why the center-frequency power requirement is optimistic. Fixed residuals per draw include 0.1 mm RMS row error, 0.6 dB gain mismatch, 100 ns group delay mismatch about the center, 5 kHz resonance scatter and −28 dB complex coupling to each nearest vertical neighbor. Original 3° phase and 0.1° roll residuals vary per cell. The gate offset is randomized within half a compressed cell, with the same realization across paired power trials.

The model assumes equalized common phase, constant sound speed, independent white input noise, a linear unclipped receiver and coherent point scattering. It approximates the noise as flat across the sweep. There is no measured impedance network, nonlinear drive, ringdown, TGC, saturation recovery, prop wash, hull EMI, correlated clutter, multipath, or thermal model. No hydrophone or prototype data was available.

## What the parts budget buys

[Receiver cost calculations](results/rx_cost.csv) use distributor quantity breaks, in USD before shipping and tax. The [AD7276](https://www.analog.com/media/en/technical-documentation/data-sheets/AD7276_7277_7278.pdf) is a candidate single-channel converter. [DigiKey prices](https://www.digikey.com/en/products/detail/analog-devices-inc/AD7276AUJZ-500RL7/2237604) used were $5.795 at 10 and $5.3668 at 25. The [OPA1654](https://www.ti.com/product/OPA1654) is a quad amplifier with 18 MHz nominal gain bandwidth. [Quoted tiers](https://www.digikey.com/en/products/detail/texas-instruments/OPA1654AIPWR/4341322) used were $3.57, $2.684 and $2.4628 at 1, 10 and 25. Allow three amplifier stages per channel. This is a pricing proxy. Verify loaded noise, filter response, stability, ADC settling, clock alignment and recovery before selecting parts.

| Receive path | One bank of ADCs and amplifiers | Both sides simultaneous | Both sides with [AFE5808A](https://www.digikey.com/en/products/detail/texas-instruments/AFE5808AZCF/2780981) instead |
|---|---:|---:|---:|
| A | $101.67 | $187.39 | $445.14 |
| B | $187.39 | $346.27 | $890.28 |

At 100-piece component rates the discrete two-sided subtotal is $157.45 A or $314.91 B. The [TI integrated front end](https://www.ti.com/product/AFE5808A) has lower noise and more functions. Its price is a comparison, not an equivalent bill of materials. A shared bank needs switches and time to alternate sides. At 40 m, a conventional 1 ms pulse plus round trip takes at least 54.3 ms, roughly 9.2 pings/s per side alternating before guard time. Raw 12-bit streams at 3 MS/s are 432 or 864 Mbit/s per bank before overhead.

One [HV7360](https://www.digikey.com/en/products/detail/microchip-technology/HV7360GA-G/6244384) at $8.85 is a price reference per transmitter. Its [pulse specifications](https://ww1.microchip.com/downloads/en/DeviceDoc/20005570A.pdf) do not establish that it can deliver this sweep into a reactive piezo for 1 ms. At 80 W an ideal matched 50 Ω sinusoidal equivalent would require 89.4 V peak and 1.79 A peak. At 15 pulses/s that is 1.2 W average delivered per side before supply losses. Real voltage, current, heating and matching require impedance versus frequency. This calculation is not a drive rating.

Against the earlier $300 hardware goal, two discrete banks plus two pulser ICs leave $94.91 A and exceed budget by $63.97 B. Missing costs include both custom arrays, impedance matching, power supplies, protection, filters, reference, gain control, clocks, PCB, FPGA or processor, storage, IMU, waterproof housing, cable, assembly, test and yield. No custom array quotes were obtained. A shared A bank leaves $180.63 before those items and switching. Prefer a single-side evaluation before pricing a full dual-side assembly.

## Measurements that would change the decision

1. Request prototype and production quotes for the 100 × 3.5 mm transmitter and the two 12-row variants, with complex impedance, free-field transmit voltage response, loaded receive sensitivity, beam patterns, phase, crosstalk and allowable 1 ms burst duty across 380–530 kHz.
2. Check source level on a calibrated hydrophone and measure quiet and motor-on in-band input PSD. At the proposed A 80 W and B 40 W reference points the model expects about 205 and 202 dB at 1 m, respectively. Replace the assumed source curve with measured levels before increasing drive.
3. Record synchronized raw channels on a known reference sphere and empty bed. Repeat at 25 and 40 m, with two known returns and varying target strength. Count false pairs per scan and assess incidence angle, slope and motion.

## Reproduce

From arrays/ using the README environment:

```sh
python link.py
python link_trials.py
python link_trials.py --bw 60000 --out results/link_40_60k.csv
python link_trials.py --distance 25 --span 120 --watts 5 20 80 --out results/link_25.csv
python link_trials.py --seed 14000 --batches 32 --watts 40 60 80 120 --targets -55 --out results/link_repeat.csv
python link_trials.py --stress --watts 40 80 160 --targets -55 --out results/link_stress.csv
python link_trials.py --no-guard --watts 40 80 --out results/link_no_guard.csv
python plot_link.py
python -m unittest
```
