"""Joint single-ping tests, with no video and no angle/range masking of the lake."""

import csv
import tempfile
from time import perf_counter

import numpy as np

import elements468 as m
import ping468 as p
from live468 import INDEX, A, bank, peaks, scan, spectrum
from test_elements468 import target


def candidates(img):
    # Two strongest separated returns in each 3 m interval avoid bed domination.
    score = img[(A >= 2) & (A <= 10)].max(0) * p.RANGES**2
    bins = []
    for start in range(10, 46, 3):
        region = np.flatnonzero((p.RANGES >= start) & (p.RANGES < start + 3))
        for i in region[np.argsort(-score[region])]:
            if all(abs(i - j) >= 10 for j in bins):
                bins.append(i)
                if len(bins) % 2 == 0:
                    break
    return bins


def frame(x, b):
    broad, filtered = scan(x, b)
    detail = {
        i: spectrum(x[p.MIDDLE, INDEX[i]], p.RANGES[i]) for i in candidates(broad)
    }
    return broad, filtered, detail


def render(img):
    return m.render(np.pad(img, ((0, 0), (0, len(m.RANGE) - len(INDEX)))))


def levels(img):
    a = render(img)
    return 20 * np.log10(
        [a[:100, 240:360].max(), a[200:350, 90:240].max(), a[192:250, 485:555].max()]
    )


def run(full):
    b = bank(full)
    times = []
    with tempfile.TemporaryDirectory() as td:
        lib = m.build(td, "ping468.cpp")
        for n in sorted(p.STEPS, key=abs):
            lake = np.load(p.CACHE / f"lake{n}.npy")
            x, clip = p.digitize(p.add_targets(lib, n, lake, 2), 560 + n)
            broad, filtered, detail = frame(x, b)
            for _ in range(4):
                t = perf_counter()
                broad, filtered, detail = frame(x, b)
                times.append((perf_counter() - t) * 1000)
            i = min(detail, key=lambda j: abs(p.RANGES[j] - p.R))
            angles, dip = peaks(detail[i])
            fixed = spectrum(x[p.MIDDLE, round(2 * p.R / p.C * p.FS)], p.R)
            fa, fd = peaks(fixed)
            if n == 0:
                np.savez(
                    m.OUT / f"oneping{len(b[0][2][0])}{p.SUFFIX}.npz",
                    broad=broad,
                    filtered=filtered,
                    detail=detail[i],
                    gate=p.RANGES[i],
                    fixed=fixed,
                )
                pt, w, k = target(4.1, 3)[0]
                added = p.record(lib, [(pt, w * 0.004, k)])
                for what, data in [("point", added), ("bed+point", lake + added)]:
                    test = p.digitize(data, 560)[0]
                    print(full, what, levels(scan(test, b)[1])[0], flush=True)
            print(
                full,
                n,
                clip,
                levels(broad)[0],
                levels(filtered),
                p.RANGES[i],
                angles,
                dip,
                fa,
                fd,
                flush=True,
            )
            yield [
                full,
                n,
                clip,
                *levels(broad),
                *levels(filtered),
                p.RANGES[i],
                *angles,
                dip,
                *fa,
                fd,
            ]
    print("compute_ms", full, np.percentile(times, [50, 95, 100]), flush=True)


if __name__ == "__main__":
    with (m.OUT / f"oneping468{p.SUFFIX}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "all_strips",
                "ping",
                "clipped",
                "ghost_before",
                "bed_before",
                "fish_before",
                "ghost_after",
                "bed_after",
                "fish_after",
                "auto_range",
                "a1",
                "a2",
                "dip_db",
                "fixed_a1",
                "fixed_a2",
                "fixed_dip_db",
            ]
        )
        for full in [False, True]:
            w.writerows(run(full))
