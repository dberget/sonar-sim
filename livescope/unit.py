"""LiveScope Plus LVS34 as a set of numbers. Each one is tagged: stated (Garmin says so), worked out (arithmetic from stated facts), or guess.
Run this file to print the arithmetic and write results/predictions.json. The predictions were written before any real picture was measured."""
import hashlib, json, math, os, time
import numpy as np

C = 1480.0                       # m/s, fresh water near 20 C (guess: depends on the lake)
N, L = 156, 0.146                # stated: elements per array, array length (Garmin marine catalogue, page 5)
ARRAYS = 3                       # stated
F0, F1 = 530e3, 1100e3           # stated
D = L / N                        # worked out: 0.936 mm between element centres
STEP = math.pi / 2               # worked out: 90 degrees of fixed phase between neighbours (see checks())
TILT = np.deg2rad([-22.5, 0., 22.5])  # worked out, and the same angle is named in US 10,890,660
WEDGE = np.deg2rad([22.5, 45.])  # worked out: each array covers this on both sides of its own straight-ahead
HALF_FAN = np.deg2rad(67.5)      # stated: 135 degrees in all
WIDE = 0.0047                    # worked out: element length across the fan that gives 20 degrees at 800 kHz
FILL = 0.9                       # guess: share of the pitch that is ceramic
XR = dict(N=96, L=0.180, F0=265e3, F1=550e3)   # stated: the LVS62, used only as a cross-check


def steer(f, d=D, step=STEP):    # angle a frequency goes to, measured from the array's own straight-ahead
    s = step / (2 * math.pi) * C / (np.asarray(f, float) * d)
    return np.arcsin(np.where(s <= 1, s, np.nan))


def freq(th, d=D, step=STEP): return step / (2 * math.pi) * C / (d * np.sin(np.abs(th)))


def lobe(f, th, n=N, d=D):       # one-way response far away, for an array wired to look to the positive side
    x = f * d * np.sin(th) / C - STEP / (2 * math.pi); q = np.rint(x)
    return np.sinc(n * (x - q)) / np.sinc(x - q)


def widths(off, n=N, d=D):
    """-3 dB width in degrees at an angle off one array: one way, two way, and after the matched filter for that angle."""
    f0 = freq(off, d); th = off + np.linspace(-.05, .05, 4001); f = np.linspace(f0 * .86, f0 * 1.14, 801)
    g = lobe(f[:, None], th[None], n, d) ** 2; h = lobe(f, off, n, d) ** 2
    def w(p): return np.rad2deg(np.ptp(th[p >= p.max() / 2]))
    return w(lobe(f0, th, n, d) ** 2), w(lobe(f0, th, n, d) ** 4), w((h @ g) ** 2)


def who(th):                     # which array and which side serves an angle from the fan's middle
    k = np.clip(np.floor((np.asarray(th) + HALF_FAN) / np.deg2rad(22.5)).astype(int), 0, 5)
    return np.array([0, 1, 2, 0, 1, 2])[k], np.array([-1, -1, -1, 1, 1, 1])[k]


def checks():
    dx = XR['L'] / XR['N']; deg = lambda x: None if np.isnan(x) else round(float(np.rad2deg(x)), 1)
    o = dict(pitch_mm=round(D * 1e3, 3), xr_pitch_mm=round(dx * 1e3, 3))
    for s in (45, 60, 90, 120, 180):
        o[f'phase_{s}'] = dict(LVS34_at_band_edges_deg=[deg(steer(f, D, math.radians(s))) for f in (F1, F0)], LVS62_at_band_edges_deg=[deg(steer(f, dx, math.radians(s))) for f in (XR['F1'], XR['F0'])])
    o['band_needed_for_22.5_to_45_kHz'] = [round(float(freq(a)) / 1e3) for a in WEDGE[::-1]]
    o['second_lobe_enters_above_kHz'] = round(.75 * C / D / 1e3)
    o['stack_height_mm'] = dict(LVS34=[round(L * 1e3 * math.sin(TILT[2]), 1), 'housing 77.5'], LVS62=[round(XR['L'] * 1e3 * math.sin(TILT[2]), 1), 'housing 101'])
    o['beam_across_deg'] = {int(f / 1e3): round(math.degrees(2 * math.asin(min(1, .443 * C / f / WIDE))), 1) for f in (559e3, 800e3, 1033e3)}
    o['lines_needed'] = dict(frequency_steered='4 phases x 3 arrays = 12, or 6 balanced pairs', fully_phased=f'{N * ARRAYS}', stated_connector_pins=21)
    return o


if __name__ == '__main__':
    dx = XR['L'] / XR['N']; A = np.arange(22.5, 45.1, 2.5)
    P = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), note='Written before any real frame was measured. Nothing here is fitted to a picture.', checks=checks())
    P['width_deg_by_angle_off_array'] = {float(a): [round(float(x), 2) for x in widths(math.radians(a))] for a in A}
    m = np.mean([widths(math.radians(a)) for a in A], 0); mx = np.mean([widths(math.radians(a), XR['N'], dx) for a in A], 0)
    P['mean_width_deg_one_way_two_way_matched'] = [round(float(x), 2) for x in m]; P['LVS62_mean_width'] = [round(float(x), 2) for x in mx]
    P['published_separation_deg'] = dict(LVS34=round(math.degrees(14 / 1200), 3), LVS62=round(math.degrees(22 / 1200), 3)); P['ratio_LVS34_over_LVS62'] = dict(predicted=round(float(m[2] / mx[2]), 3), published=round(14 / 22, 3), published_rounding_range=[round(13.5 / 22.5, 3), round(14.5 / 21.5, 3)])
    P['picture_test'] = ['Six 22.5 degree slices, seams at 0, 22.5 and 45 degrees either side of the fan middle.', 'In each slice blur across the beam grows 2.4 times from its inner edge to its outer edge, then snaps back to sharp at the next seam.', 'A fully phased array would instead change smoothly, with no snap back.', 'Closer than about 5 m the picture stays about as smeared as the array is long, because fixed wiring cannot focus.']
    txt = json.dumps(P, indent=1); P['sha256_of_the_above'] = hashlib.sha256(txt.encode()).hexdigest(); os.makedirs('results', exist_ok=True)
    f = 'results/predictions.json'
    if os.path.exists(f): print('predictions already frozen, not overwriting')
    else: open(f, 'w').write(json.dumps(P, indent=1))
    print(json.dumps(P, indent=1))
