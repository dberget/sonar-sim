# Transducer stack model and cost study

**Start with a narrow ceramic coupon and the existing mapping test.** Request a separate 1–3 composite sample quotation. Spend on full rows after measuring loaded impedance, forward output, receive sensitivity, phase repeatability and neighboring-channel coupling. This study has no vendor bids, measured samples or on-water results.

## What the newer work changes

- [Bottom mapping](../mapping/README.md) scores median depths in half-meter map cells across multiple readings. On its simulated weak-mud, weeds and rock case with a visor, four receivers over 24 mm achieved 3 cm typical and 13 cm 90th-percentile error. Six over 40 mm gave 3 and 12 cm. This is a strong case for a cheap mapping experiment. It does not establish recovery of two reflectors in a single gate. The [earlier 12-row study](APERTURE.md) asked that harder question. The first mapping transmitter is 135 mm with 45 mm receivers, unlike both full arrays.
- Low-cost strips need their own impedance check. For a skinned 3.5 × 2 × 45 mm ceramic, the [coupon sensitivity cases](results/coupons.csv) put the impedance dip at 566 or 413 kHz. The TX equivalent at 455 kHz ranges from capacitive to inductive. Neither value is a measured bound. Scaling the static capacitance of a larger plate is inadequate as a circuit model at resonance, so measure complex impedance before selecting a tuning inductor.
- [Stationary ice sonar](../still/README.md) uses A's 12 rows over 120 mm and a known bottom. In [the +10 dB cover run](../still/results_cover_10dB.json), 20 m, 0.1 mm weed movement, −36 dB target, 4 mm motion, self-steadied subtraction found 100% versus 20% for normal imaging on 60 evaluation scenes. At 0.2 mm weed movement an almost frozen target fell to 8.3% with subtraction. [Full-wave tests](../still/results_still_wave.json) were more sensitive to sway. The [200 kHz run](../still/results_weeds_200k.json) uses assumed off-design parameters. Treat it as a different transducer project.
- [Frequency search](../mapping/results/results_evolve.json) explored 270/630 and 270/330/690 kHz combinations. [Calculated responses](results/stack_bands.csv) at fixed voltage put 270/630/690 kHz down 27/18/29 dB for matched ceramic and 21/8/17 dB for composite relative to 455 kHz, before propagation. These are extrapolations outside the design band. Apply separate TX and RX spectra and power limits to the frequency search. A dedicated low and high band pair may be necessary. Pooling raw scores from these research tracks would conflate different targets, power normalizations and metrics.

## Electrical and acoustic model

![Impedance and response](results/stack.png)

[stack.py](stack.py) solves a 1-D reciprocal thickness-mode plate with two mechanically loaded faces. A complex stiffness accounts for mechanical loss. The coupled equations are T = cᴰS − hD and V = tD/εˢ − h(u_front + u_back), using outward displacements. Dielectric conductance is in parallel. The face transfer matrices propagate pressure and velocity through each layer to 1.5 MRayl water. The receiver load is 100 kΩ in parallel with 100 pF. All tiles of a channel are assumed parallel and perfectly in phase.

[STEMiNC's SM411 table](https://www.steminc.com/piezo/PZ_property.asp) supplies density 7.8 g/cm³, thickness coupling 0.45 and mechanical Q 85. The nominal 4,400 m/s stiffened speed is an approximation consistent with its frequency constant. The model uses clamped relative permittivity 1,100 and loss tangent 0.014. [Smart Material](https://smart-material.com/piezoelectric-products/1-3-composites-arrange-fill-random-fiber/) lists about 15 MRayl at 45% fill and coupling near 0.62. Composite speed 3,650 m/s, clamped permittivity 480, Q 30 and loss 0.02 are assumptions. They must be replaced with lot data. The strip sensitivity case uses 3,400 m/s and coupling 0.55 to illustrate possible mode shifts. A 2–3 mm strip is narrower than its thickness. A 1-D plate cannot predict its lateral modes. [Published array research](https://pmc.ncbi.nlm.nih.gov/articles/PMC8157294/) supports testing composites to reduce lateral vibration.

The [624-row sweep](results/stacks.csv) spans 380–530 kHz in 1 kHz steps. It includes a 0.4 mm polymer skin on every face, even bare, plus the following candidate quarter-wave transformations. The layers are impedance targets, not verified resin recipes.

| Matching layers from plate toward water | Nominal thickness | Ceramic minimum SNR | Composite minimum SNR |
|---|---|---:|---:|
| Skin alone | none added | −0.7 dB | 6.7 dB |
| 3 MRayl epoxy | 1.37 mm | 5.7 dB | **10.0 dB** |
| 6 MRayl filled epoxy | 1.59 mm | **9.7 dB** | 7.0 dB |
| 9 then 3 MRayl | 1.76 then 1.37 mm | 8.0 dB | 6.5 dB |

These are A's worst-frequency equivalent SNR values at 40 m from [the fixed thickness comparison](results/faces.csv), light backing, −55 dB point and the [reference water/noise model](LINK_BUDGET.md). Each frequency is evaluated as if it had the full pulse energy. The five-band simulation divides energy across the pulse. For the highlighted faces, moving the rear termination from 0.5 to 3 to 8 MRayl lowers A's floor from 9.7 to 8.7 to 6.6 dB for ceramic and 10.0 to 7.5 to 3.9 dB for composite. A heavier backing may improve damping. Ringdown, finite backing reflections and inter-row isolation need measurements.

| Nominal stack | TX impedance at 455 kHz | A RX impedance | B RX impedance per segment | A / B loaded receive dB re 1 V/µPa |
|---|---:|---:|---:|---:|
| 4.4 mm ceramic, filled face | 165 − j363 Ω | 80 − j176 Ω | 107 − j235 Ω | −189.4 / −189.6 |
| 3.3 mm composite, epoxy | 368 − j271 Ω | 179 − j132 Ω | 238 − j176 Ω | −186.4 / −186.5 |

**The driver assumptions changed.** With the same 100 × 3.5 mm TX and hypothetical 70 V RMS, 1.7 A RMS primary limits, direct average real in-pulse power is 6.1 W ceramic or 8.0 W composite. An ideal 2× voltage ratio gives 24.5 or 32.0 W. Voltage and current limits are applied across the entire sweep. A lossless ratio optimized for each load tops out near 53 W on ceramic and 84 W on composite before the A/B caps. No actual transformer, voltage rating, acoustic duty limit or thermal behavior has been validated. Do not use these simulation limits as hardware ratings.

[GPU reruns](results/stack_trials.csv) use each calculated SNR spectrum with common phase equalization, existing residual mismatch, a 160 mm vertical aperture and 1,024 paired trials per configuration at 40 m. Direct drive gave 94–95% separation but 4.2–5.5% false second returns. With 6 dB additional assembly loss, A reached 78.0% ceramic or 83.7% composite and B reached 92.0% or 93.1%. The plane-wave calculation predicts optimistic 81% and 72% forward conversion before aperture efficiency. Seams, parasitic modes, losses, impedance matching and reverberation could erase that advantage. These numbers do not validate the prior 40 m hardware claim.

## Cost model in USD, one side, acoustic head only

[STEMiNC 3.5 mm](https://www.steminc.com/PZT/en/piezoelectric-plate-45x45x35mm-55-khz) was listed at $39.57 and [5 mm](https://www.steminc.com/PZT/en/energy-harvesting-plate-45x45x5mm-740-khz) at $26.07. One blank has enough nominal lanes for the inexpensive mapping trial. For full arrays these are cost references only. The 3.5 mm part cannot supply a 4.4 mm plate and the 5 mm part requires finishing and re-electroding. Custom processing charges are unknown.

| Per-side build | A | B |
|---|---:|---:|
| RX channels and parallel ceramic pieces | 12 × 6 | 24 × 5 |
| 45 mm blank equivalents with TX and yield | 8 | 13 |
| Ceramic stock equivalent | $209–317 | $339–514 |
| Ceramic stock plus illustrative assembly | $539–2,117 | $765–2,890 |
| Composite RX pieces | 36 | 48 |
| Composite cost with 100 mm square stock price P | 2P + $256–1,356 | 3P + $280–1,500 |

[Cost worksheet](results/stock.csv) assumes 12 usable lanes per 45 mm blank or 28 per 100 mm square before 85% yield. Ceramic RX tile lengths are nominally 40 or 36 mm. Composite lengths are 80 or 90 mm. Allow for kerfs and seams when defining active length. Three ceramic or two composite pieces form the transmitter. Lean assembly is 3 hours plus 3 minutes per tile at $40/h and $60 consumables. Lab assembly is 8 hours plus 8 minutes per tile at $90/h and $180 consumables. The $250 composite sheet in the CSV is an example variable only. [Smart Material publishes a quote form instead of a price](https://smart-material.com/order/prices-1-3-composites/). These scenarios exclude specialist tooling, minimum order, external machining, engineering, calibration tank, environmental qualification, electronics, enclosure, freight and tax. They are neither vendor quotes nor volume forecasts. Two full sides roughly double recurring parts. The old $300 full-device goal is unsupported by these routes.

## Reproduce

From arrays/, using the README environment, run stack.py, stock.py, plot_stack.py and stack_trials.py in that order with python. Run python -m unittest for regression checks.
