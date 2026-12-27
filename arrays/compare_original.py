"""Verify matched trials, summarize images and package a gain-controlled replay."""

import base64
import csv
import json
from pathlib import Path

import numpy as np

from original_lakes import OUT, draws
from sonar_frames import CACHE, KINDS, ORIGINAL, SEEDS
from sonar_images import load, render


def sunflower(kind, seed):
    data = []
    for mode in ("now", "A", "B"):
        with np.load(
            CACHE.parent / "sun_images_256_v1" / f"{kind}_{seed}_{mode}.npz"
        ) as f:
            data.append(dict(f))
    return data


def verify():
    assert ORIGINAL
    for i, kind in enumerate(KINDS):
        for seed in range(96000 + 100 * i, 96000 + 100 * i + SEEDS):
            for mode in ["now", "A", "B"]:
                name = f"{kind}_{seed}_{mode}.npz"
                with (
                    np.load(CACHE / name) as x,
                    np.load(CACHE.parent / "sun_images_256_v1" / name) as y,
                ):
                    np.testing.assert_array_equal(x["cases"], y["cases"])
                    if mode == "now":
                        np.testing.assert_array_equal(
                            x["cases"][::5, 3:], np.array([z[:3] for z in draws(seed)])
                        )
    print("Matched current and prior cases on all 65 backgrounds.")


def report():
    with (OUT / "five_band.csv").open() as f:
        d = list(csv.DictReader(f))
    assert len(d) == 1950
    with (OUT / "comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "kind",
                "layout",
                "mode",
                "hits45",
                "hits55",
                "false",
                "pct45",
                "pct55",
                "false_pct",
                "pass",
            ]
        )
        for k in ["all", *KINDS]:
            b = [r for r in d if k == "all" or r["kind"] == k]
            hits = [
                sum(int(r["hit"]) for r in b if r["ts"] == str(t) and r["count"] == "2")
                for t in (-45, -55)
            ]
            false = sum(int(r["pairs"]) > 0 for r in b if r["count"] != "2")
            n = len(b) // 5
            w.writerow(
                [
                    k,
                    "X468",
                    "five_band",
                    *hits,
                    false,
                    *np.round(100 * np.array([*hits, false]) / [n, n, 3 * n], 2),
                    int(min(hits) > 0.9 * n and false < 0.05 * 3 * n),
                ]
            )
            for folder, name in [(OUT, "X468"), (OUT.parent, "sunflower256")]:
                with (folder / "visible_summary.csv").open() as src:
                    for r in csv.DictReader(src):
                        if r["kind"] == k and r["method"] in [
                            "gated_AA",
                            "gated_AB",
                            "overview",
                        ]:
                            w.writerow(
                                [
                                    k,
                                    name,
                                    *[
                                        r[key]
                                        for key in [
                                            "method",
                                            "hits45",
                                            "hits55",
                                            "false",
                                            "pct45",
                                            "pct55",
                                            "false_pct",
                                            "pass",
                                        ]
                                    ],
                                ]
                            )


def encode(image, ref):
    db = 10 * np.log10(np.maximum(image / ref, 1e-12))
    return base64.b64encode(
        np.clip(np.rint((db + 48) * 3), 0, 255).astype("u1")
    ).decode()


def gallery():
    frames = {}
    for i, k in enumerate(KINDS):
        seed = 96000 + 100 * i
        d = load(k, seed)
        s = sunflower(k, seed)
        original = np.load(OUT / f"five_{k}.npy")
        frames[k] = []
        for n, (_, count, ts, r, _, e) in enumerate(d[0]["cases"][:5]):
            row = [r, e, encode(original[n], 2e-8)]
            for data in [d, s]:
                images = render(data, n)
                row.extend(
                    encode(images[key], 0.004) for key in ["gated_AA", "gated_AB"]
                )
            frames[k].append(row)
    template = Path(__file__).with_name("gain_view.html").read_text()
    for old, new in [
        ("256 RECEIVERS", "3 × 156 X  /  256 SUNFLOWER"),
        ("How much gain reveals the pair?", "Crossed strips and sunflower"),
        (
            "Compare the same ping across three processing stages.",
            "Same simulated scene. The left panel uses the original five-band model. The other two share a 300 W transmit model and reconstruction.",
        ),
        (
            "<option>980 → 1040 kHz</option><option>1040 → 1040 kHz</option>",
            "<option>1040 → 1040 kHz</option><option>980 → 1040 kHz</option>",
        ),
        ('value="0"', 'value="-4"'),
        ("el('gain').value=0", "el('gain').value=-4"),
        (
            "The right panel reconstructs fitted returns and can introduce false pairs.",
            "The two reconstructed panels can introduce false pairs. The ping selector applies to those two panels. The left panel is an illustrative model with its own amplitude reference, not Garmin footage.",
        ),
        (
            "'Original overview','Adaptive beams','Fused reconstruction'",
            "'X · five-band overview','X · reconstructed','Sunflower · reconstructed'",
        ),
        (
            "2+i+(i===2?el('prior').selectedIndex:0)",
            "i===0?2:1+2*i+el('prior').selectedIndex",
        ),
    ]:
        assert old in template
        template = template.replace(old, new)
    (OUT / "compare.html").write_text(
        template.replace("/*REPLAY*/", json.dumps(frames))
    )


if __name__ == "__main__":
    verify()
    report()
    gallery()
    from sonar_gallery import page

    fig = page([("rocks", 0, 4), ("surface", 0, 4), ("timber", 0, 4)], compare=True)
    fig.savefig(OUT / "compare.png", dpi=125)
