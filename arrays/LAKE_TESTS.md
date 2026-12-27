# Random lake sector tests

The 256-channel sunflower uses the forward 1040 kHz A ping at 300 W for 1.8 ms and 10 rpm. Each test is a single observation in a 28–31 m window. No temporal fusion or end-to-end timing was tested. The simulator uses local sectors and randomized signed point scatterers. Bed profile, surface roughness, object layouts and material amplitudes are synthetic proxies. No obstruction, refraction, multipath, moving schools or realistic swim bladder response is modeled. Open water has a deeper bed. Injected pairs can overlap clutter.

Eight unseen backgrounds per environment each have 15 draws of position, phase, strength difference and noise. Each draw is shared across modes and five cases. There are 120 pairs per strength and 360 controls per environment. Background reuse limits independence. Seeds 30000–31299 were reserved for development and 70000–71299 for validation. Reported thresholds apply to percentages pooled within each environment.

[Results by environment](results/lake_summary.csv) include the following measures.

* Fixed and adaptive estimates use the [receiver trial criteria](RECEIVER_SWEEP.md) for pairs 35.56 cm apart at 28.5–30.8 m. A false split means a 20–60 cm pair in the search block with zero or one injected target. Background fish in bait schools can be genuine pairs, so this is a conservative nuisance count, not a fish identification error rate.
* The filter estimates bottom elevation in three subranges from measured beam power. It broadens suppression when peaks differ and adds surface rejection for persistent near-surface energy. The adaptive detector also requires both elevations within 2.6–8.9 degrees and at least 90% range pulse agreement. Filter-only rows omit these gates. Weak-pair detection was 48.53% fixed, 74.23% filter only and 73.97% adaptive. False splits were 17.67%, 13.23% and 6.11% respectively.
* Overview and beam image score local visibility at the known nearest range bin before screen rendering. The latter uses maximum whitened matched-beam power over azimuth. Each peak must be within 10 cm of its assigned elevation arc, with spacing error at most 7 cm and a valley at least 3 dB below the weaker peak. The control check uses the same small window around a hypothetical pair. Its rate cannot be compared with whole-block false splits. No absolute brightness, perceptual quality or motion criterion is included. The [example](results/lake_profile.png) uses separately normalized profiles for the first weak open-water draw.

## Reproduce from arrays/

Activate the local virtual environment first.

```sh
export SONAR_FORWARD=1 SONAR_VIEW=A VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for i in 0 1 2 3; do
    python lake_sweep.py valid 8 15 "$i" 4
done
python lake_picture.py
python lake_report.py
python lake_profile.py
python -m unittest
```
