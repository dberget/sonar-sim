import numpy as np

from pursuit import Head, run
from simultaneous import BANDS, Rig, bars, trial, write


def check():
    cases = {
        "center": {},
        "offset": {"lateral": 0.18},
        "double": {"lateral": 0.18, "power": 2},
        "refocus": {"lateral": 0.18, "focus": 0.18},
        "both": {"lateral": 0.18, "focus": 0.18, "power": 2},
    }
    results = list(trial(Rig("opposed", 80), "B", 40, range(55000, 55008), cases))
    for row in results:
        row["mj"] *= cases[row["case"]].get("power", 1)
    write("results/offaxis_control.csv", results)
    for x in [0, 0.18, -0.18]:
        for focus in (0, x):
            power = []
            for f in BANDS:
                grid, y = bars("B", 40, f, 0, False, focus)
                power.append(abs(np.interp(x, grid, y)) ** 2)
            if x == 0:
                ref = np.mean(power)
            print(x, focus, 10 * np.log10(np.mean(power) / ref))
    rows = []
    for n, s in [(8, 2), (12, 3)]:
        for r in run(
            Head("B", s, n, (None, None)),
            range(75000, 75016),
            [(0.18, 0), (-0.18, 0), (-0.18, 0.45), (0.18, -0.45)],
            1024,
            gap=0.38,
            penalty=0.012,
            grid=(0, -0.5, 0.5),
        ):
            rows.append(r)
            write("results/offaxis_plain.csv", rows)


if __name__ == "__main__":
    check()
