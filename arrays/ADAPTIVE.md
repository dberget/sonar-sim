# Programmable fish finder array at 40 m

Use the 24-channel A as the next simulation baseline and keep 36-channel B as the wider comparison. Both use 12 rows spanning 320 mm per side. Each row has two or three 120 mm receive segments respectively. These are variants of the original designs. In particular, A is now segmented too. Use the same host interface for both. Two phase-coherent, independently programmable transmit drives 80 mm apart allow simultaneous cancellation of strong returns. Preserve the option of switching those drives among more positions for sequential looks.

## What the detector actually saw

Each scene has one fish-present and one fish-absent recording with shared clutter and noise. A hit requires the single winning candidate to exceed a frozen threshold and lie within 1 cm in slant range and 20 cm in depth of the fish at the middle ping. False alarms are measured per blank 32 cm local range window around a known 40 m region, not per lake scan. We do not score horizontal localization. There is no minimum separation test between two live fish here.

| Simulated layout | Vertical span | Hits / 768 | False / 768 |
|---|---:|---:|---:|
| A | 160 mm | 81.4% | 2.3% |
| B | 160 mm | 79.3% | 2.5% |
| A | 320 mm | 95.6% | 3.0% |
| B | 320 mm | 93.6% | 2.5% |
| One segment per row, dual drive | 320 mm | 91.3% | 2.2% |
| One segment per row, single drive | 320 mm | 22.0% | 3.1% |
| Single drive, 10 dB extra clipping headroom | 320 mm | 36.7% | 2.3% |

These results use one to four bright facets. The single-drive controls use the same energy schedule and individually fitted models. Extra headroom assumes unchanged input noise. A and B use an ideal horizontal combination before noise and clipping, with gain normalization that limits B's advantage. This comparison cannot establish the optimal channel count or a hardware link margin. On the 320 mm layouts, hits fall to 89.6% and 85.2% for gaps below 55 cm. Same-slant hits are 94.8% and 93.0%. See [160 mm](results/adaptive_test.csv), [320 mm](results/adaptive_320_test.csv) and [controls](results/software.csv) for counts and Wilson intervals conditional on the simulator. The fixed comparator changes the pulse sequence and detector together.

## Rough rocks break the original calibration

Replace the facets with visible samples from a 25–50 cm radius sphere with 2% radial jitter and matched total squared scattering weights. Hold the fish, mud, noise and channel errors fixed. Rock height and surface extent change, so the old facet gap no longer measures distance to the surface. On the first 192 paired test scenes, A drops from 184 hits and 7 false alarms to 95 and 140. B drops from 180 and 7 to 90 and 129. The one-segment dual-drive control gives 83 and 123 on rough scenes. A detector trained on bright facets interprets complex rock structure as fish.

### How much can a software update recover?

[Fresh rough scenes](results/rough_fit.csv) use 384 rough training pairs, 256 rough calibration blanks and 320 independent test pairs. Both models below use thresholds calibrated on rough blanks. Only the training distribution changes.

| Array | Facet training, hits / false | Rough training, hits / false | Any candidate in tolerance |
|---|---:|---:|---:|
| A | 35.9% / 0.6% | 56.9% / 2.8% | 187/320 (58.4%) |
| B | 29.4% / 1.9% | 56.6% / 5.0% | 183/320 (57.2%) |

The last column uses truth to check the eight peaks before classification. It bounds what ranking alone can achieve with this list. The [wider rejection pattern](results/candidate_coverage.csv) alone covers 187 and 182 fish, versus 50 and 51 for narrow rejection. The next comparison should form multiple independently focused views and suppress several rock directions before peak selection. Recalibrate for the combined search and evaluate on fresh lakes. B's 16 false calls equal 5%, missing the strict limit. A's 95% Wilson interval for false alarms extends to 5.26%.

## Relationship to Claude's simulations

[Quiet-zone results](../mapping/results/results_quiet.json) are a warning about geometry and generalization. In [quiet.py](../mapping/quiet.py) the headline found rate sets its threshold on test blanks. Read the blind threshold columns for a threshold fixed before testing. With 12 rows over 160 mm at 20 m, shifting by 0.15° yields 52% hits with 18% false, despite a 45% headline at a different threshold. At 40 m a held null produces 1% hits and 4% false even with an assumed 15 dB noise advantage. Four sequential sources give 0% and 4%.

Those experiments use a 4 m deep bed, horizontal distance, an extended fish near visible rock faces, static scenes, 12 ping equivalents and a scoring region around the true fish. Our rough stress test retains a moving point fish above a deeper bed, different bandwidth and gain, and no rock shadows. The numbers answer different questions. [votes_data.py](../mapping/votes_data.py) offers a useful next experiment by deriving many views from one recording and holding out entire lakes. Its six bands spanning 270–810 kHz still need a feasible transducer model.

## Signal model and split

Three 380–530 kHz sweeps 60 ms apart use 0.5, 2.5 and 5 mJ nominally. The pilot locates the strong return. Its apparent angle across frequency and residual energy set two cancellation directions, updated after the second shot. The last sweep reverses direction. Two receive rejection widths and five radial velocity hypotheses yield eight candidate peaks above the estimated rock. A boosted tree scores each peak without scene labels at inference.

The mud strip includes 1,936 samples before rock substitution and a surface image. The nominal fish sits 30–110 cm above the strongest facet, within 18 cm laterally and 8 cm in slant range, with half at identical slant. Target strength varies from −58 to −52 dB. Fish velocities span ±0.15 m/s radial, ±0.20 lateral and ±0.12 vertical, updated between pings. Boat speed is 1.5 m/s. Channel gain and phase errors and clipping are simulated. The horizontal pattern uses a carrier-frequency approximation. No within-pulse Doppler, electronics validation or measured lake recordings are included.

Use 640 pairs for fitting, 256 for development, 512 separate blanks for the 97th percentile threshold and 768 paired tests. Designs share seeds. Results are exploratory across design choices. A previous wider-array run retained the old steering table and was discarded. The 320 mm cache uses the corrected v2 geometry.

## Capture once, change the receive software

[array_replay.py](array_replay.py) simulates each segment with separate gain, phase, noise and clipping before summation. It records 3 × 721 × 12 × 2 or 3 complex spectral samples, motion offsets, timing, frequencies, geometry, clipping fractions and actual transmit settings. These are simulated band-limited channel measurements without labels. Reprocessing holds transmitted pulses fixed even when a new focus would have changed the pilot decision. Its first candidate is diagnostic only. The table above predates independent segment capture.

For a prototype, retain synchronized per-element samples before beamforming, a shared clock, calibration data, hardware timestamps, clipping flags, transmit waveform references and IMU data. Avoid irreversible analog row summation. Test overlapping pointed sectors against parallel elements at equal power, area and channel count before fixing face angles. Software can combine recorded views but cannot restore clipped samples or illuminate a direction that received little energy.

## Reproduce from arrays/

Use the sonar Python environment with scikit-learn 1.10.0 and SciPy 1.18.1. These runs use NumPy on the local CPU. Set ADAPT_DIR to a fresh writable cache prefix when changing the model.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2
for span in 160 320
do
  export ADAPT_SPAN=$span
  python adaptive.py
  python adaptive_score.py --test
done
python simple_head.py
python transfer.py
python simple_score.py
python rough_fit.py
python candidate_audit.py
python array_replay.py /tmp/sonar-demo.npz --capture A
python array_replay.py /tmp/sonar-demo.npz --focus -0.2 0 0.2
python -m unittest
```
