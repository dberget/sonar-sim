"""Lock the decision threshold on separate empty cells. Compare operating modes."""

import numpy as np

from simultaneous import Rig, evaluate, trial, write


def compare():
    rows = []
    for d in (40, 25):
        for name in "BA":
            baseline = None
            for rig in [
                Rig(),
                Rig("opposed", 80),
                Rig("relay", 80),
                Rig("linear", 80),
                Rig("overlap", 80),
                Rig("opposed", 80, "stagger"),
            ]:
                # One active TX at -40 mm also models switching one plate off.
                if d == 25 and rig.code in ("relay", "overlap"):
                    continue
                stats, y, energy = next(
                    trial(rig, name, d, range(59000, 59016), {"center": {}}, raw=True)
                )
                train = stats[:, 0, :1024]
                k = np.quantile(
                    train[3] - 0.015 * train[4] - 0.12 * (train[4] - train[5]), 0.99
                )
                held = stats[:, :, 1024:]
                truth = y[1024:]
                rule = (k, 0.015, 0.12, False)
                score = evaluate(held, truth, rule, distance=d)
                block = np.array(
                    [
                        evaluate(
                            held[:, :, i : i + 128],
                            truth[i : i + 128],
                            rule,
                            distance=d,
                        )["nominal"]
                        for i in range(0, len(truth), 128)
                    ]
                )
                if baseline is None:
                    baseline = block
                delta = block - baseline
                rows.append(
                    dict(
                        design=name,
                        range=d,
                        rig=rig.label(),
                        mj=energy,
                        delta=delta.mean(),
                        paired_se=delta.std(ddof=1) / np.sqrt(len(delta)),
                        **score,
                    )
                )
                write("results/sim_control.csv", rows)
                print(name, d, rig.label(), score["nominal"])


if __name__ == "__main__":
    compare()
