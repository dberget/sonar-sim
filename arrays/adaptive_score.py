"""Fit, select, calibrate and evaluate without using test labels for decisions."""

import csv
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from adaptive import ROOT, SPLITS, SUFFIX


def load(name, split):
    first, n = SPLITS[split]

    def read(i):
        with np.load(ROOT / f"{name}_{split}_{i}.npz") as z:
            return tuple(z[k] for k in ("x", "fixed", "truth"))

    return tuple(
        np.concatenate(x) for x in zip(*(read(i) for i in range(first, first + n, 32)))
    )


def labels(x, truth):
    return np.all(
        abs(x[:, :, :2] - np.repeat(truth[:, :2], 2, axis=0)[:, None, :])
        <= [0.01, 0.20],
        2,
    ) & (np.arange(len(x))[:, None] % 2 == 1)


def features(x):
    # Candidate features only. Never pass the true position, geometry, seed or class.
    f = x[:, :, 2:]
    return np.concatenate([f, f[:, :, 12:36] / (0.1 + f[:, :, 36:60])], 2).reshape(
        len(x) * 8, -1
    )


def train(dataset):
    x, _, truth = dataset
    model = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=2,
        random_state=91,
        early_stopping=False,
    )
    return model.fit(features(x), labels(x, truth).ravel())


def predict(model, dataset):
    x, base, _ = dataset
    scores = model.decision_function(features(x)).reshape(len(x), -1)
    idx = scores.argmax(1)
    return {
        "fixed": base,
        "adaptive": np.column_stack([scores.max(1), x[np.arange(len(x)), idx, :2]]),
    }


def rates(pred, truth, cut):
    score, r, z = pred.T
    good = (abs(r[1::2] - truth[:, 0]) <= 0.01) & (abs(z[1::2] - truth[:, 1]) <= 0.2)
    return good, good & (score[1::2] > cut), score[::2] > cut


def wilson(mask):
    p = mask.mean()
    n = len(mask)
    z = 1.96
    a = p + z * z / (2 * n)
    b = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    c = 1 + z * z / n
    return [round(100 * t / c, 2) for t in (a - b, a + b)]


def run(test=False):
    rows = []
    raw = []
    for name in "AB":
        model = train(load(name, "fit"))
        stage = "test" if test else "tune"
        ds = load(name, stage)
        truth = ds[2]
        cal = predict(model, load(name, "cal") if test else ds)
        for method, est in predict(model, ds).items():
            cut = np.quantile(cal[method][::2, 0], 0.97, method="higher")
            good, det, fp = rates(est, truth, cut)
            print(
                name,
                stage,
                method,
                round(cut, 3),
                "located,det,false",
                *(round(t.mean() * 100, 2) for t in [good, det, fp]),
            )
            for i in range(len(truth)):
                raw.append(
                    [
                        name,
                        method,
                        i,
                        *truth[i],
                        *est[2 * i : 2 * i + 2].ravel(),
                        int(det[i]),
                        int(fp[i]),
                    ]
                )
            for key, mask in {
                "all": np.ones(len(truth), bool),
                "same": truth[:, 2] == 1,
                "other": truth[:, 2] == 0,
                "single": truth[:, 3] == 1,
                "multi": truth[:, 3] > 1,
                "close": truth[:, 4] < 0.55,
                "far": truth[:, 4] >= 0.55,
                "weak": truth[:, 7] < -55,
                "strong": truth[:, 7] >= -55,
                "off_axis": abs(truth[:, 5]) > 0.12,
                "fast": abs(truth[:, 6]) > 0.10,
            }.items():
                a, b = det[mask], fp[mask]
                rows.append(
                    [
                        name,
                        method,
                        key,
                        cut,
                        len(a),
                        a.sum(),
                        b.sum(),
                        round(100 * a.mean(), 2),
                        *wilson(a),
                        round(100 * b.mean(), 2),
                        *wilson(b),
                    ]
                )
    with open(f"results/adaptive{SUFFIX}_{stage}.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "design",
                "method",
                "group",
                "cut",
                "n",
                "hits",
                "false_count",
                "hit_pct",
                "low95",
                "high95",
                "false_pct",
                "false_low95",
                "false_high95",
            ]
        )
        w.writerows(rows)
    with open(f"results/adaptive{SUFFIX}_{stage}_raw.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "design",
                "method",
                "pair",
                "range",
                "depth",
                "same",
                "facets",
                "gap",
                "lateral",
                "radial",
                "ts",
                "blank_score",
                "blank_range",
                "blank_depth",
                "fish_score",
                "fish_range",
                "fish_depth",
                "hit",
                "false",
            ]
        )
        w.writerows(raw)


if __name__ == "__main__":
    run("--test" in sys.argv)
