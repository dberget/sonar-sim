"""LVS32 as a cross-check: the LVS34 model with only the element count changed to 96. Same pitch, band, wiring. Nothing adjusted.
Separation is defined here first: the mean, over a slice (22.5 to 45 degrees off an array, every 2.5), of the -3 dB width after the matched filter, at 100 ft. It is the same figure the locked predictions.json used.
Not blind: Garmin's 14 and 22 inches were both known when this was written."""
import json, math, os, time
import numpy as np, unit as U
A = np.arange(22.5, 45.1, 2.5); m = lambda n: float(np.mean([U.widths(math.radians(a), n, U.D)[2] for a in A])); inch = lambda w: 1200 * math.tan(math.radians(w)); a, b = m(156), m(96)
o = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), definition=__doc__.split('\n')[1], blind=False, array_length_mm=round(96 * U.D * 1e3, 1), LVS34=dict(width_deg=round(a, 3), inches=round(inch(a), 1), published=14), LVS32=dict(width_deg=round(b, 3), inches=round(inch(b), 1), published=22), ratio=dict(predicted=round(b / a, 3), published=round(22 / 14, 3), rounding_range=[round(21.5 / 14.5, 3), round(22.5 / 13.5, 3)]), LVS32_scaled_from_the_published_14_inches=round(14 * b / a, 1))
f = 'results/prediction_lvs32.json'
if not os.path.exists(f): json.dump(o, open(f, 'w'), indent=1)
print(json.dumps(o, indent=1))
