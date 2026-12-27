"""Offline replay with selectable layout, gain and display style."""

import base64
import json
from pathlib import Path

import numpy as np

from hybrid_summary import KINDS, OUT, read


def build():
    winner = (OUT / "selected.txt").read_text().strip()
    frames = {}
    for i, k in enumerate(KINDS):
        rows = read(OUT / winner / "fresh" / f"trials_{i % 3}.csv")
        row = next(r for r in rows if r["kind"] == k)
        stacks = [
            np.load(OUT / key / "fresh" / f"{k}.npy") for key in [winner, "regular146"]
        ]
        frames[k] = []
        for n in range(5):
            record = [float(row["r"]), float(row["el"])]
            for data in stacks:
                for mode in (2, 1, 0):
                    db = 10 * np.log10(np.maximum(data[n, mode] / 0.021, 1e-12))
                    record.append(
                        base64.b64encode(
                            np.clip(np.rint((db + 48) * 3), 0, 255).astype("u1")
                        ).decode()
                    )
            frames[k].append(record)
    page = Path(__file__).with_name("gain_view.html").read_text()
    for a, b in [
        ("Sunflower sonar", "Crossed sonar"),
        ("256 RECEIVERS", "468 RECEIVERS"),
        ("How much gain reveals the pair?", "Centered or resolved?"),
        (
            "Compare the same ping across three processing stages. Move gain to reveal faint echoes or wash out detail.",
            "The centered display blends fitted echoes within 45 cm. Use the resolved panel to check whether one mark could be two fish.",
        ),
        (
            'id="prior" aria-label="Previous ping"><option>980 → 1040 kHz</option><option>1040 → 1040 kHz</option>',
            'id="prior" aria-label="Receiver geometry"><option>Variable pitch · 180 mm</option><option>Original X · 146 mm</option>',
        ),
        ('id="truth" checked', 'id="truth"'),
        (
            "The right panel reconstructs fitted returns and can introduce false pairs.",
            "The first two panels use fitted echoes. The last shows adaptive beam power.",
        ),
        (
            "'Original overview','Adaptive beams','Fused reconstruction'",
            "'Centered','Resolved','Adaptive beams'",
        ),
        ("2+i+(i===2?el('prior').selectedIndex:0)", "2+i+3*el('prior').selectedIndex"),
        (
            "'040b18','0b1c35','273659','73405d','d56135','ffb644','fff9d5'",
            "'030811','060e1b','4c262b','9b3c1c','e6701d','ffbc48','fff8c1'",
        ),
        ("28 dB", "31 dB"),
        ("+g+28)*6/28", "+g+31)*6/31"),
    ]:
        assert a in page
        page = page.replace(a, b)
    (OUT / "replay.html").write_text(page.replace("/*REPLAY*/", json.dumps(frames)))


if __name__ == "__main__":
    build()
