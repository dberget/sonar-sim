# Headless lake recorder

[Mobile preview](survey.html) · [Per-layout calibration results](crosscheck.csv) · [Fixed calibration](reduced.csv) · [Transfer replay](transfer.json)

## Proposed build

Keep the transom mount and one captive cable. Use five 150 mm receive bars per side spanning 40.5 mm, at 0, 6.75, 21.5, 31 and 40.5 mm along the slope. Center the group on the previous six-row centroid. Two side transmitters plus a downward transceiver give 13 physical acoustic elements and 11 receive inputs.

Alternate port, starboard and down shots every 50 ms. Switch the two sides into five simultaneous phase-matched converters and reserve one input for down. This six-converter concept needs front-end tests for recovery, settling, crosstalk and phase repeatability. Keeping one preamp per bar allows switching after initial amplification. The simulation assumes ideal selection. The lower-cost four-row design would use four side converters plus down. The system can capture useful terrain data without electronic along-boat steering. Follow the boat trajectory and use cross-pass calibration.

Place the IMU close to the wet head. Run a single cable to an above-water module for GNSS, clock, power, storage and wireless sync. Survey antenna-to-head offsets and draft. Save timestamped, calibrated bottom picks, attitude, positioning quality and calibration version locally even when the phone is absent. Preserve sample provenance and gaps. Store a rolling raw buffer for troubleshooting. Reserve storage for the observation journal independently of compressed tiles. An illustrative 20 shots/s × (48 header bytes + 48 bottom samples × 8 bytes) is 31.1 MB/hour before compression. A six-channel continuous 120 ksample/s complex stream with two 16-bit components would be 10.37 GB/hour. Actual duty cycle and processing will change these budgets.

## Trials

Compare the 13, 25 and 49 receive input models with [mapping.csv](../mapping.csv). The 24 m grid, 800 m revisit, two near-shore loops and eight starting positions are paired. The first three maps recovered 91.95%, 92.00% and 91.95% of true one-foot contour samples within 1 m using soundings. With the shoreline estimator these were 97.76%, 97.81% and 97.76%. Full row sums were used for mapping. The split simulations apply 0.25 mm gaps and independent 0.25 dB and 2° RMS component errors to the same strip model. No additional front-end noise penalty or power consumption was simulated. The original fixed side transmitters constrain along-track steering regardless of the receiver split.

The reduced comparison uses different irregular vertical spans and receiver counts. Counts of 3, 4, 5 and 6 have spans of 15, 24.5, 40.5 and 40.5 mm respectively. These are candidate layouts rather than a pure count experiment. Six nominal 30 m acoustic strips per layout are reused across a synthetic 3.81 ha lake. Each half of the strip library uses the other half for its range correction in crosscheck.csv. The mobile illustration uses the fixed historical correction, reduced.csv, five rows and start zero. The shared shallow residual model comes from the six-row study, so close-bank behavior needs retesting per layout. Receiver noise uses the same relative signal model. The shoreline estimator assumes the known water boundary. These are design comparisons on one terrain, not measured product accuracy.

| Rows per side | Soundings only | Including estimated banks | Worst start with estimates | P95 depth error of filled soundings |
|---|---:|---:|---:|---:|
| 3 | 85.69% | 91.58% | 90.74% | 20.52 cm |
| 4 | 91.02% | 96.60% | 95.24% | 10.63 cm |
| 5 | 91.80% | 97.40% | 96.57% | 8.62 cm |
| 6 | 91.63% | 97.25% | 96.30% | 9.04 cm |

## Sync experiment

A local SQLite transfer simulates original and mobile stores. Tiles contain 64 × 64 half-metre cells, clipped at edges. Each has signed centimetres plus a provenance byte for absent, measured or estimated depths. The first 18 of 55 compressed tiles are replayed twice. After both stores close, one tile is deliberately damaged. On restart a checksum manifest identifies the damaged tile and all missing tiles. The next sync is empty. Decoded bytes match the original grid for all four configurations. Checksums detect damage only. Production needs authenticated pairing and transport, versioned survey IDs, a geographic coordinate reference and water-level metadata. No native app, radio or real device was involved. The HTML file embeds separate rendered chart images and cell data, so it is larger than the tile payload.

Run fewer.py, regrid.py, crosscheck.py, transfer.py and preview.py with python. Run node smoke.js to check the preview controls. The scripts assume the existing lake simulation libraries.
