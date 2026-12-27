# Is a second transmitter worth it?

Design B benefits from two transmit positions when the point is near the center of the beam and moderately strong. It matters less whether the plates fire together. Keep the single-transmitter mode for weak targets. Check motion, angular coverage and measured channel isolation before committing to another power stage.

![Drive patterns and separation results](results/simultaneous.png)

## Same energy, same target for false pairs

Two 100 × 5 mm PZT transmit bars 80 mm apart vertically share 8 mJ in a 1 ms event per side. One centered bar is the baseline. Both designs have eight vertical rows over 120 mm. A uses eight 24 cm bars and B uses sixteen 18 cm segments. Nominal target strength is −55 dB and weak is −60 dB. Each test requires the point and the distributed bed in the same known slant-range cell, 1 m apart vertically, both depths within 20 cm. All runs include 6 dB additional loss. False pairs are declarations on a bed-only cell.

[Calibrated comparison](results/sim_control.csv) uses 1,024 independent calibration cells per configuration to aim for 1% false pairs, then 1,024 fresh cells per condition. The achieved rates vary. A false rate per scan cannot be inferred. All numbers below are percentages at 40 m.

| Drive | A nominal | A weak | A false | B nominal | B weak | B false |
|---|---:|---:|---:|---:|---:|---:|
| Single 380–530 kHz | 84.3 | 24.2 | 0.49 | 91.1 | 55.7 | 1.17 |
| Simultaneous up and down, full band | 87.8 | 17.5 | 1.37 | 95.3 | 48.7 | 1.46 |
| Simultaneous 380–492.5 and 530–417.5 kHz | 85.8 | 18.1 | 1.27 | 94.0 | 42.0 | 1.56 |
| Sequential full-band up and down, 0.5 ms each | 89.6 | 20.4 | 1.76 | 96.0 | 41.7 | 0.88 |
| Simultaneous full band and staggered receivers | 87.6 | 18.1 | 0.98 | 95.4 | 44.9 | 1.07 |

For B, simultaneous opposite slopes gained 4.2 percentage points over one centered TX, paired standard error 1.0 point over eight hardware draws. Sequential gained 4.9 points, standard error 0.7. The small difference between the two dual-source modes does not establish a winner. Moving the single bar 40 mm from center only improved B by 0.3 points. Each hardware draw covers 128 cells. The paired error excludes calibration uncertainty and model bias.

## Ideas that looked promising or broke

The [46 configurations per design](results/sim_screen.csv) use 256 cells each. [Fixed-rule validation](results/sim_validate.csv) uses 1,024 new cells. These use one detector setting across configurations. Their absolute scores differ from the recalibrated table.

- **Clean separation between codes did not predict useful images.** B split the band into 380–446 and 530–464 kHz sweeps with worst normalized cross-correlation −47.2 dB across lags, versus −21.8 dB for opposite full-band sweeps. Nominal recovery fell from 94.4% to 85.4%. Three narrower simultaneous sweeps reached 83.2%. The signal from a given transmitter only samples part of the band in these modes. This is a modeled waveform correlation, not electrical isolation.
- **Passive beam shaping and mixed tuning.** The screen includes alternating 4.45/5.15 mm receive plates, 260 mm radius parabolic sag, ±10° row tilts, ±4 mm stagger, an ideal quadratic delay plate with 1 dB loss, and a partial reflector represented by an attenuated second source 16 mm away. B's passive reflector reduced the single-source screen from 91.4% to 80.9%. Combining opposite sweeps, stagger, alternating tuning and 9 mm transmit height at 15° achieved 83.8% nominal and 40.9% weak on validation. The plain opposite pair achieved 94.4% and 34.1%. No 3-D scattering or reflection measurements validate these approximations.
- **Synthetic aperture.** Three coherently focused pings 60 ms apart at 1.5 m/s span 18 cm. At fixed total energy, B's opposing sweeps reached 94.8% nominal and 50.6% weak with 0.1 mm RMS range error. At 0.5 mm error nominal fell to 52.1%. With uncompensated 1 cm/s radial drift, recovery was just 0.6%. At 455 kHz that speed moves the target 0.6 mm per ping, near a cancellation for three samples. This specific speed is a stress case. No claim that all moving targets fail.
- **Off-axis** at 18 cm along track, B's opposing sweeps fell to 58.7% nominal from 94.4%. The current decoder focuses along-track at the center. Acquiring a whole fan is still unresolved.
- **Range-adaptive operation.** [Mode selection](results/sim_adapt.csv) allows either plate switching or changing their program on the same two-TX head. Low and high half-band commands vary beamwidth through frequency. A 512-cell screen at each distance maximized nominal recovery minus twice the false percentage. Both A and B chose one full-band sweep at 25 m and sequential opposite sweeps at 40 m. On 1,024 new cells B reached 100% and 95.7% respectively, with 0.10% and 0.78% false pairs. This is a two-distance rule with known range. It needs a previous range estimate or interleaved pings in practice.

## Does motion help identify a fish?

[Velocity test](results/sim_motion.csv) uses one angularly focused broadside point with random phase and ±6 mm range uncertainty. Five trial speeds from −1 to +1 m/s and a half-millimeter delay grid compete. There are 512 stationary and 512 moving cases per condition, with moving speed magnitudes uniformly 0.4–1.1 m/s. Correct direction requires the correct nonzero sign. SNR is normalized for this test, independently of the acoustic budget.

With B at 20 dB SNR, simultaneous opposing sweeps got all 512 isolated directions correct with zero stationary false-motion calls. Add an equally strong stationary echo and direction accuracy drops to 60.7%. At 10 dB even the isolated case had 27.7% false motion. The single-slope range and speed estimates are highly coupled. This experiment uses a one-echo decoder and does not establish fish classification.

## Model and reproduction

The forward model samples continuous-phase drives at 2.048 MHz complex baseband and uses the thickness-mode stack and electrical limits in [the transducer study](TRANSDUCERS.md). The Golay variant overlays complementary binary phase codes on CHIRPs. The receiver orthogonalizes filters within five frequency windows and projects every transmitter into every filter, preserving coherent cross terms and white noise variance. Steering includes actual nominal transmit positions and receive geometry. Decoding uses the existing Metal one-versus-two fit with an adjustment for the expected thermal energy of extra filter outputs. A larger filter bank otherwise raises the detection threshold simply by adding noise coordinates.

The new simulator approximates along-track bar integration and segment focusing at band centers and uses effective post-focus gain, phase, coupling and positioning errors. The synthetic aperture uses subband phase and a rectangular-envelope approximation for drift. The separate speed test time-scales the summed broadside waveform through a frozen channel. The model assumes synchronized drives and calibrated transfer functions. It omits direct TX-to-RX feedthrough, electrical cross-talk, saturation, ring-down, mutual loading, 3-D multipath and realistic extended fish. Results should be compared within each experiment.

Run from arrays/. Rig identifiers list code, TX span in mm, geometry, receive tuning, TX height in mm, tilt in degrees and ping count.

```sh
python simultaneous.py
python sim_validate.py
python sim_control.py
python sim_adapt.py
python sim_motion.py
MPLBACKEND=Agg python plot_sim.py
OMP_NUM_THREADS=4 python -m unittest
```
