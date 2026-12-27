"""Range-adaptive ping selection on the same pair of 5 mm transmitters."""

from simultaneous import Rig, trial, write
from wild import evaluate


def run():
    rows = []
    for name in "AB":
        for d in (25, 40):
            group = []
            for code in (
                "linear",
                "low",
                "high",
                "opposed",
                "split",
                "overlap",
                "relay",
            ):
                # One active upper plate on single-waveform pings.
                rig = Rig(code, 80)
                x, y, mj = next(
                    trial(rig, name, d, range(61000, 61012), {"center": {}}, raw=True)
                )

                def measure(a, b, x=x, y=y, d=d):
                    return evaluate(
                        x[:, :, a:b], y[a:b], (5, 0.015, 0.12, False), distance=d
                    )

                train = measure(0, 512)
                score = train["nominal"] - 2 * train["false"]
                group.append(
                    dict(
                        design=name,
                        distance=d,
                        code=code,
                        mj=mj,
                        training_score=score,
                        **measure(512, None),
                    )
                )
            best = max(group, key=lambda x: x["training_score"])
            rows.extend([dict(**x, chosen=int(x is best)) for x in group])
            write("results/sim_adapt.csv", rows)
            print(name, d, best)


if __name__ == "__main__":
    run()
