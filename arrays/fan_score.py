"""Fit complex receive weights and a candidate classifier on separate scenes."""

import csv
import sys

import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import HistGradientBoostingClassifier

from adaptive_score import wilson
from fan import METHODS
from fan_capture import ROOT, SPLITS


def data(name, key, e, tilt=0.22):
    start, n = SPLITS[key]
    rows = []
    for i in range(start, start + n):
        with np.load(ROOT / f"features_{name}_{i}_{tilt}_{e}.npz") as f:
            rows.append(dict(f))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def labels(ds):
    pos = np.abs(ds["x"][..., :2] - ds["truth"][:, None, None, :2])
    ok = np.all(pos <= [0.01, 0.2], axis=-1)
    ok[:, 0] = False
    return ok


def learn(ds):
    # Maximize the measured ratio of power on aligned fish vs clutter patches.
    ok = labels(ds)

    def cov(b):
        return b.conj().T @ b / len(b)

    pos = cov(ds["beam"][ok])
    neg = cov(ds["beam"][~ok])
    return eigh(pos, neg + 0.2 * np.eye(len(neg)))[1][:, -3:]


def features(ds, w):
    x = ds["x"][..., 2:]
    p = abs(ds["beam"] @ w) ** 2
    return np.concatenate((x, p), axis=-1).reshape(-1, x.shape[-1] + 3)


def train(ds):
    w = learn(ds)
    model = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=2,
        random_state=14,
        early_stopping=False,
    )
    model.fit(features(ds, w), labels(ds).ravel())
    return w, model


def predict(ds, fit):
    w, model = fit
    out = dict(zip(METHODS, ds["scores"].transpose(2, 0, 1, 3)))
    for key, p in [
        ("learned", abs(ds["beam"] @ w[:, -1]) ** 2),
        (
            "combined",
            model.decision_function(features(ds, w)).reshape(ds["x"].shape[:-1]),
        ),
    ]:
        idx = p.argmax(-1)
        coords = np.take_along_axis(
            ds["x"][..., :2], idx[..., None, None], axis=2
        ).squeeze(2)
        out[key] = np.concatenate([p.max(-1)[..., None], coords], axis=2)
    out["conservative"] = out["combined"]
    return out


def evaluate(t, p, cut):
    good = np.all(abs(p[:, 1, 1:] - t[:, :2]) <= [0.01, 0.2], axis=1)
    return good, good & (p[:, 1, 0] > cut), p[:, 0, 0] > cut


def report(key):
    summary = []
    pairs = []
    for name in "AB":
        for e in [8, 40, 160]:
            fit = train(data(name, "fit", e))
            cal = predict(data(name, "cal", e), fit)
            for tilt in [0, 0.22] if key == "dev" else [0.22]:
                ds = data(name, key, e, tilt)
                t = ds["truth"]
                for method, p in predict(ds, fit).items():
                    q = 0.99 if method == "conservative" else 0.97
                    cut = np.quantile(cal[method][:, 0, 0], q, method="higher")
                    good, hit, fp = evaluate(t, p, cut)
                    if method in ["joint", "learned", "combined", "virtual"]:
                        print(
                            name,
                            e,
                            tilt,
                            method,
                            len(t),
                            good.sum(),
                            hit.sum(),
                            fp.sum(),
                            flush=True,
                        )
                    summary.append(
                        [
                            name,
                            e,
                            tilt,
                            method,
                            len(t),
                            cut,
                            good.sum(),
                            hit.sum(),
                            fp.sum(),
                            100 * hit.mean(),
                            *wilson(hit),
                            100 * fp.mean(),
                            *wilson(fp),
                            100 * ds["clip"].mean(),
                            labels(ds).any(2)[:, 1].sum(),
                        ]
                    )
                    for i, row in enumerate(p):
                        pairs.append(
                            [
                                name,
                                e,
                                tilt,
                                method,
                                SPLITS[key][0] + i,
                                *t[i],
                                *row.flatten(),
                                int(hit[i]),
                                int(fp[i]),
                            ]
                        )
    for suffix, header, rows in [
        (
            "",
            "design mJ tilt method n cut localized hits false detection lo hi false_pct fp_lo fp_hi clipped_pct candidate_coverage",
            summary,
        ),
        (
            "_pairs",
            "design mJ tilt method seed range depth same facets nominal_gap x vr ts blank_score blank_r blank_z score r z hit fp",
            pairs,
        ),
    ]:
        with open(f"results/fan_{key}{suffix}.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(rows)


if __name__ == "__main__":
    report(sys.argv[1])
