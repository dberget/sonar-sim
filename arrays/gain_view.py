"""Package actual replay matrices for a standalone, offline gain control."""

import base64
import json

import numpy as np

from lake_sweep import IMAGE_OUT
from sonar_gain import KINDS, REF, load, render


def build():
    frames = {}
    for i, k in enumerate(KINDS):
        d = load(k, 96000 + 100 * i)
        frames[k] = []
        for n, (_, count, ts, r, _, e) in enumerate(d[0]["cases"][:5]):
            images = render(d, n)
            row = [r, e]
            for key, ref in REF.items():
                db = 10 * np.log10(np.maximum(images[key] / ref, 1e-12))
                row.append(
                    base64.b64encode(
                        np.clip(np.rint((db + 48) * 3), 0, 255).astype("u1")
                    ).decode()
                )
            frames[k].append(row)
    template = (
        __import__("pathlib").Path(__file__).with_name("gain_view.html")
    ).read_text()
    (IMAGE_OUT / "gain.html").write_text(
        template.replace("/*REPLAY*/", json.dumps(frames))
    )


if __name__ == "__main__":
    build()
