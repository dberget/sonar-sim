from pathlib import Path
import json
root=Path(__file__).resolve().parent
rows={'aligned':'0.1° roll uncertainty','nominal':'0.3° roll uncertainty','weak':'0.3° and weak echoes','shim':'0.3° plus 1° fixed error'}
r={k:json.loads((root/(k+'.json')).read_text()) for k in rows}
assert all(v['seeds']==list(range(200,206)) for v in r.values())
out=['''# Transom mapper simulation

[Comparison plot](survey.png) · [CAD overview](README.md)

Each scenario covers 17,280 grid cells in six 30 m passes. Each 0.5 m cell needs at least three accepted estimates. Absolute depth errors and fractions over 50 cm use filled cells only. The within-20-cm score uses **all** cells, counting empty ones as failures. No smoothing or hole filling was added. Results reuse the same six synthetic beds, so nearby cells and repeated scenarios are correlated.

| Scenario | Offset (m) | Filled | Median (cm) | P90 (cm) | Over 50 cm | Within 20 cm of truth, all cells |
|---|---|---:|---:|---:|---:|---:|''']
for band in r['nominal']['bands']:
    for key,label in rows.items():
        vals=r[key]['bands'][band]
        out.append(('| '+label+' | '+band+' | {coverage_pct:.1f}% | {median_cm:.1f} | {p90_cm:.1f} | {over_50cm_of_filled_pct:.1f}% | {within_20cm_pct:.1f}% |').format(**vals))
out.append('''
## Scope

The test runs the actual mud.py echo model and consumer.py delay beamformer with the CAD row positions and a 150 mm aperture. A flat transom with 170 mm draft puts the side transmitter 213 mm below calm water. Each 30 m pass has 134 side pings 150 ms apart, 1.5 m/s speed, ±3° roll, ±1.5° yaw, ±12 cm heave and a 5 cm surface disturbance parameter. Lake seeds 200–205 have 4 m reference depth, humps, slope, rocks, mud, weeds and surface reflections. The visor uses the existing 20 mm diffraction approximation.

Each case uses 450 kHz center frequency and 60 kHz bandwidth. Nominal echoes use the model's 20 dB relative signal-to-noise setting near 15 m. Weak echoes use 10 dB. Roll uncertainty denotes the standard deviation of a constant Gaussian offset drawn once per pass. Additional ping jitter has 30% of that standard deviation. The fixed error case adds +1° to the nominal angle used to reconstruct the same echoes. It models uncorrected sensor-to-array misalignment. A tilted bracket can be compensated if the head measures its own orientation accurately.

The 1–25 m strip is on **one side**. No downward depth estimate, second side or motor was simulated. Depth truth is the smooth bed under rocks and weed returns. Heave, draft, yaw and horizontal positioning are assumed known. This model excludes hull reflections, bubbles, transom flex, sound-speed gradients, transmit recovery and electronic interference between shots. The separate line-of-sight check cannot establish drag or impact resistance.

## Reproduce

From mapping/pod run `python survey.py 6`, then use the same interpreter for plot.py and report.py. The acoustic simulation uses CPU PyTorch with four workers. The full CAD check runs in the separate CadQuery environment.
''')
(root/'SURVEY.md').write_text('\n'.join(out))
