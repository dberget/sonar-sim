"""Cross asymmetric acoustic stacks with sparse layouts and detector rules."""

import math
from itertools import product

import numpy as np
import torch

from aperture import coherent_predict, coherent_table, geometry
from lake3d import F
from link import Budget, legacy_snr
from link_trials import simulate
from stack import AREAS, BACKS, FACES, GRID, Stack, drive, levels, write

BW = 150000
BINS = F + np.arange(-2, 3) * BW / 5


class Unit(Budget):
    def response_db(self, distance, hz):
        return -self.gain(distance)


def spectra(name):
    b = Budget(name)
    choices = [
        Stack(m, t / 10, f, k)
        for m, t0 in [("PZT", 44), ("1-3", 33)]
        for t, f, k in product(range(t0 - 6, t0 + 7), FACES, BACKS)
    ]
    tx = [s.solve(GRID, AREAS["TX"]) for s in choices]
    rx = [s.solve(GRID, AREAS[name]) for s in choices]
    # SNR in dB separates into additive source and receiver terms.
    recv = np.array([levels(b, GRID, tx[0], x, 1) for x in rx])
    src = np.array([levels(b, GRID, x, rx[0], drive(x, 8, 2)[0]) - recv[0] for x in tx])
    floor = (src[:, None, :] + recv).min(-1)
    configs = {
        "ceramic": (choices.index(Stack("PZT", 4.4, "filled", "light")), 1),
        "composite": (choices.index(Stack("1-3", 3.3, "epoxy", "light")), 1),
    }
    picks = {key: (i, i, k) for key, (i, k) in configs.items()}
    for a, c in product(range(2), repeat=2):
        n = len(choices) // 2
        view = floor[a * n : (a + 1) * n, c * n : (c + 1) * n]
        i, j = np.unravel_index(view.argmax(), view.shape)
        picks["PC"[a] + "PC"[c]] = (i + a * n, j + c * n, 2)
    out = {}
    for key, (i, j, k) in picks.items():
        v, w = drive(tx[i], 8, k)
        curve = levels(b, GRID, tx[i], rx[j], v)
        out[key] = (
            {
                "design": name,
                "stack": key,
                "tx": str(choices[i]),
                "rx": str(choices[j]),
                "ratio": k,
                "watts": w,
                "min_db": min(curve),
                "mean_db": curve.mean(),
            },
            np.interp(BINS, GRID, curve),
        )
    return out


def layouts():
    for n, mm in product([6, 8, 12], [120, 160, 220]):
        yield f"g{n}-{mm}", geometry(n, mm)
    for key, pos in {
        "pairs6": [0, 4, 64, 71, 154, 160],
        "edges8": [0, 5, 17, 38, 119, 142, 153, 160],
        "core8": [0, 60, 68, 73, 81, 91, 102, 160],
        "ruler6": [0, 1, 4, 10, 12, 17],
        "uniform8": np.linspace(0, 160, 8),
        "edges12": [0, 4, 11, 24, 37, 53, 107, 128, 138, 148, 156, 160],
    }.items():
        z = np.array(pos) * (9 if key == "ruler6" else 1)
        yield key, (z - z.mean()) / 1000


def measure(
    name, z, table, device, seeds, curves, loss=6, *, bw=BW, budget=None, **kwargs
):
    r = torch.tensor([40.0], device=device)
    samples = [
        simulate(
            r, s, name, r.new_tensor(z), bw, 40, False, budget or Unit(name), **kwargs
        )
        for s in seeds
    ]
    bed, point, noise, truth = (torch.cat(x) for x in zip(*samples))
    for key, curve in curves.items():
        amp = r.new_tensor(10 ** ((curve - legacy_snr(40) - loss) / 20))[
            None, :, None, None
        ]
        blocks = []
        for f in [0, 10**0.5, 1, 10 ** (-0.25)]:
            iq = noise + amp * (bed + point * f)
            blocks.append(
                torch.cat(
                    [
                        coherent_predict(chunk, table, 1, diagnostics=True)
                        for chunk in iq.split(128)
                    ]
                )
            )
        yield (
            key,
            torch.stack(blocks).cpu().numpy().transpose(2, 0, 1),
            truth.cpu().numpy(),
        )


OLD = (9 + math.log(3), 0.015, 0, True)
RULES = [OLD] + list(
    product(
        [0, 5, 9 + math.log(3), 14, 20],
        [0, 0.005, 0.015, 0.04, 0.08],
        [0, 0.05, 0.12, 0.2, 0.3],
        [False, True],
    )
)


def evaluate(stats, truth, rule, height=1, distance=40):
    k, p, q, guard = rule
    one, deep, upper, gain, energy, best = stats
    use = gain > k + p * energy + q * (energy - best)
    if guard:
        use &= abs(np.sin(one) - np.sin(deep)) * distance <= 0.35
    correct = (
        use
        & (abs(np.sin(deep) - np.sin(truth)) * distance <= 0.2)
        & (abs((np.sin(upper) - np.sin(truth)) * distance + height) <= 0.2)
    )
    hits = 100 * correct.mean(1)[1:]
    return {
        "k": k,
        "p": p,
        "q": q,
        "guard": int(guard),
        "false": 100 * use[0].mean(),
        "strong": hits[0],
        "nominal": hits[1],
        "weak": hits[2],
        "average": hits.mean(),
    }


def rank(row):
    return row["average"] - 10 * max(0, row["false"] - 1.5)


def run():
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(device)
    stacks = {name: spectra(name) for name in "AB"}
    write(
        "results/wild_stacks.csv",
        [v[0] for group in stacks.values() for v in group.values()],
    )
    shapes = dict(layouts())
    screen = []
    for key, z in shapes.items():
        if np.diff(z).min() < 0.0035:
            continue
        table = coherent_table(40, z, device, BW, True)
        for name in "AB":
            for st, x, y in measure(
                name,
                z,
                table,
                device,
                range(26000, 26002),
                {s: v[1] for s, v in stacks[name].items()},
            ):
                best = max((evaluate(x, y, r) for r in RULES), key=rank)
                screen.append(
                    dict(design=name, layout=key, rows=len(z), stack=st, **best)
                )
        print(key, max(screen[-12:], key=rank))
        write("results/wild_screen.csv", screen)
    validate(screen, shapes, stacks, device)


def validate(screen, shapes, stacks, device):
    results = []
    for name in "AB":
        pool = [row for row in screen if row["design"] == name]
        chosen = [
            max([x for x in pool if x["rows"] == n], key=rank) for n in (6, 8, 12)
        ]
        chosen += [max([x for x in pool if x["stack"] == "PP"], key=rank)]
        chosen += [
            x
            for x in pool
            if x["layout"] == "g12-160"
            and x["stack"] in ("ceramic", "composite", "PP", "PC", "CP", "CC")
        ]
        for key in sorted({x["layout"] for x in chosen}):
            z = shapes[key]
            table = coherent_table(40, z, device, BW, True)
            group = {x["stack"]: x for x in chosen if x["layout"] == key}
            for loss in (6, 9):
                for st, x, y in measure(
                    name,
                    z,
                    table,
                    device,
                    range(28000, 28016),
                    {s: stacks[name][s][1] for s in group},
                    loss,
                ):
                    cfg = group[st]
                    rule = tuple(cfg[k] for k in ("k", "p", "q", "guard"))
                    for label, params in [
                        ("original", OLD),
                        ("unguarded", (*OLD[:3], False)),
                        ("selected", rule),
                    ]:
                        results.append(
                            dict(
                                design=name,
                                layout=key,
                                stack=st,
                                loss=loss,
                                rule=label,
                                **evaluate(x, y, params),
                            )
                        )
                    print(results[-1])
                    write("results/wild_validation.csv", results)


if __name__ == "__main__":
    run()
