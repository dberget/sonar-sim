"""Search retuned heads at constant burst power, including changes of scale."""

import math
from typing import NamedTuple

import numpy as np
import torch

from aperture import coherent_table
from lake3d import F
from stack import AREAS, Stack, drive, levels, write
from wild import Unit, evaluate, layouts, measure, rank


class Head(NamedTuple):
    khz: int = 455
    width: int = 150
    tx_mm: float = 3.5
    tilt: int = 25
    layout: str = "g12-160"
    material: str = "PP"


def spectrum(name, h):
    center = h.khz * 1000
    f = np.linspace(center - h.width * 500, center + h.width * 500, 151)
    scale = F / center
    b = Unit(name, tx_height=h.tx_mm / 1000, width=120000 / scale)

    def make(letter, side):
        t, face = {
            ("P", "TX"): (4.4, "filled"),
            ("P", "RX"): (4.8, "epoxy"),
            ("C", "TX"): (3.3, "filled"),
            ("C", "RX"): (3.9, "bare"),
        }[letter, side]
        area = 0.10 * b.tx_height if side == "TX" else AREAS[name]
        return Stack("PZT" if letter == "P" else "1-3", t * scale, face, "light").solve(
            f, area, scale
        )

    tx = make(h.material[0], "TX")
    rx = make(h.material[1], "RX")
    v, power = drive(tx, 8, 2)
    return b, levels(b, f, tx, rx, v)[15::30], power


def candidates():
    yield Head()
    for k in (250, 330, 395, 455, 530, 625, 750, 900):
        yield Head(k, round(k * 0.33), 3.5, 20)
        yield Head(k, round(k * 0.33), round(5 * 455 / k, 1), 20, "g8-120")
    for w in (35, 75, 230, 300):
        yield Head(width=w)
    rng = np.random.default_rng(862)
    for _ in range(80):
        k = int(rng.choice([250, 330, 395, 455, 530, 625, 750, 900]))
        yield Head(
            k,
            round(k * rng.choice([0.12, 0.22, 0.33, 0.48, 0.6])),
            float(rng.choice([2, 3.5, 5, 7, 9])),
            int(rng.choice([15, 20, 25, 30])),
            str(
                rng.choice(
                    [
                        "g6-120",
                        "g8-120",
                        "g12-160",
                        "edges8",
                        "edges12",
                        "g12-220",
                        "core8",
                        "pairs6",
                    ]
                )
            ),
            str(rng.choice(["PP", "PC", "CP", "CC"])),
        )


def run(factorial=False):
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    shapes = dict(layouts())

    def test(h, names, seeds, height=1, lateral=0, loss=6):
        z = shapes[h.layout]
        args = {
            "bw": h.width * 1000,
            "center": h.khz * 1000,
            "tilt": math.radians(h.tilt),
        }
        table = coherent_table(40, z, device, delay_search=True, **args)
        for name in names:
            b, curve, power = spectrum(name, h)
            _, x, y = next(
                measure(
                    name,
                    z,
                    table,
                    device,
                    seeds,
                    {"trial": curve},
                    loss,
                    budget=b,
                    height=height,
                    lateral=lateral,
                    **args,
                )
            )
            rule = (5, 0.015, 0.05, False) if len(z) == 12 else (5, 0.015, 0.12, False)
            yield dict(
                design=name,
                **h._asdict(),
                watts=power,
                height=height,
                lateral=lateral,
                loss=loss,
                **evaluate(x, y, rule, height),
            )

    def save(path, data):
        write("results/roam_" + path + ".csv", data)

    if factorial:
        from itertools import product

        data = []
        for k, mm, tilt, mat in product([395, 455], [3.5, 9], [15, 25], ["PP", "CC"]):
            h = Head(k, round(k * 0.33), mm, tilt, "g12-160", mat)
            data.extend(test(h, "AB", range(43000, 43008)))
            save("factorial", data)
        return
    screen = []
    for i, h in enumerate(dict.fromkeys(candidates())):
        screen.extend(test(h, "AB", range(31000, 31002)))
        if i % 10 == 0:
            save("screen", screen)
            print(i, max(screen, key=rank))
    save("screen", screen)
    validation = []
    for name in "AB":
        pool = [x for x in screen if x["design"] == name]
        picks = [Head()]
        for subset in (
            pool,
            [
                x
                for x in pool
                if x["layout"].startswith("g8") or x["layout"].endswith("8")
            ],
            [x for x in pool if x["material"] == "PP"],
            [x for x in pool if x["layout"] in ("pairs6", "g6-120")],
        ):
            win = max(subset, key=rank)
            picks.append(Head(*(win[k] for k in Head._fields)))
        for h in dict.fromkeys(picks):
            for a, l, loss in [
                (1, 0, 6),
                (1, 0, 9),
                (0.6, 0, 6),
                (1, 0.18, 6),
                (1.5, 0, 6),
            ]:
                validation.extend(test(h, name, range(32000, 32008), a, l, loss))
                save("validation", validation)
            print(name, h)


if __name__ == "__main__":
    run()
    run(factorial=True)
