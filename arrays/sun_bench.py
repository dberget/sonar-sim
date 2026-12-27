"""Full rotating frame, unequal-strength moving-head comparison."""

import csv
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from time import perf_counter

import numpy as np

import ping468 as p
from live468 import INDEX, A
from multifocus import make_fit
from runlive468 import levels
from sunflower468 import cache, geometry
from test_elements468 import target
from transmit468 import ALTERNATE, weight


def overview_bank(arr):
    a = np.deg2rad(A)
    weights = 1 + 0.9 * np.cos(
        2
        * np.pi
        * (arr[:, 2] - arr[:, 1])
        / np.sqrt(2)
        / (np.ptp(arr[:, 2]) * np.sqrt(2) + 0.001)
    )
    blocks = []
    for start, stop, step in [
        (0, 30, 3),
        (30, 100, 10),
        (100, 300, 25),
        (300, len(INDEX), 80),
    ]:
        for i in range(start, stop, step):
            j = min(i + step, stop)
            r = p.RANGES[(i + j) // 2]
            yaw = r / p.C * p.RPM * np.pi / 30
            xyz = np.stack(
                (-np.cos(a) * np.sin(yaw), np.cos(a) * np.cos(yaw), np.sin(a)), 1
            )
            path = np.sqrt(r * r + (arr * arr).sum(1) - 2 * r * (xyz @ arr.T)) - r
            b = np.exp(2j * np.pi * p.F / p.C * path) * weights / weights.sum()
            low = p.RANGES[i]
            rows = (
                len(A)
                if low <= 7.8
                else min(len(A), 3 + int(np.rad2deg(np.arcsin(7.8 / low)) / 0.15))
            )
            blocks.append((i, j, b[:rows].astype("F")))
    return blocks


def init_worker(arr, name, strategy):
    global memory, samples, tables, layout, mode
    mode = strategy
    memory = SharedMemory(name)
    samples = np.ndarray(
        (len(arr), len(INDEX)), np.complex64, buffer=memory.buf, order="F"
    )
    tables = {}
    layout = arr


def detail_block(start):
    if start not in tables:
        ids = np.flatnonzero((p.RANGES >= start) & (p.RANGES < start + 3))
        tables[start] = (ids, make_fit(p.RANGES[ids], layout, mode))
    ids, fit = tables[start]
    return {ids[i]: (a, d) for i, a, d in fit.run(samples[:, ids[0] : ids[-1] + 1])}


class Processor:
    def __init__(self, arr, strategy="standard"):
        self.blocks = overview_bank(arr)
        self.memory = SharedMemory(create=True, size=len(arr) * len(INDEX) * 8)
        self.samples = np.ndarray(
            (len(arr), len(INDEX)), np.complex64, buffer=self.memory.buf, order="F"
        )
        self.samples.fill(0)
        self.workers = [
            ProcessPoolExecutor(
                1,
                mp_context=mp.get_context("spawn"),
                initializer=init_worker,
                initargs=(arr, self.memory.name, strategy),
            )
            for _ in range(3)
        ]
        for t in self.details():
            t.result()

    def details(self):
        return [
            w.submit(detail_block, start)
            for start, w in zip(range(10, 46, 3), self.workers * 4)
        ]

    def frame(self, x):
        self.samples[:] = x[:, INDEX]
        tasks = self.details()
        # Beamform the displayed 25 ft of depth plus interpolation guard.
        # No change to precision search which still visits all range blocks.
        overview = np.zeros((len(A), len(INDEX)), dtype="f")
        denom = np.maximum((abs(self.samples) ** 2).mean(0), 1e-20)
        for i, j, b in self.blocks:
            power = abs(b @ self.samples[:, i:j]) ** 2
            overview[: len(b), i:j] = power * np.minimum(500 * power / denom[i:j], 1)
        detail = {}
        for task in tasks:
            detail.update(task.result())
        return overview, detail

    def close(self):
        for w in self.workers:
            w.shutdown()
        self.memory.close()
        self.memory.unlink()


def benchmark(width, strategy="standard"):
    arr = geometry(width)
    from contextlib import closing

    with closing(Processor(arr, strategy)) as processor:
        yield from frames(processor, arr, width)


def frames(processor, arr, width):
    with tempfile.TemporaryDirectory() as td:
        lib = p.m.build(td, "ping468.cpp")
        for n in sorted(p.STEPS, key=abs):
            lake = np.load(
                cache(width, 92761 if len(arr) != 468 else 785213) / f"lake{n}.npy"
            )
            for i in [-1, 1]:
                pt, v, k = target(
                    p.R, 6 + i * np.rad2deg(p.D / (2 * p.R)), -4 * (n + 0.5) + 0.4 * i
                )[0]
                lake += p.record(
                    lib, [(pt, v * weight(-56 - i) * np.exp(1j * i * 0.65), k)], arr=arr
                )
            x, clip = p.digitize(lake, 156 + n)
            img, detail = processor.frame(x)
            peak = levels(img)[0]
            idx = min(detail, key=lambda i: abs(p.RANGES[i] - p.R))
            a, d = detail[idx]
            sep = np.deg2rad(a[1] - a[0]) * p.RANGES[idx]
            for j in range(6):
                t = perf_counter()
                img, detail = processor.frame(x)
                ms = 1000 * (perf_counter() - t)
                yield [n, j, ms, clip, peak, p.RANGES[idx], sep, d, *a, len(detail)]


if __name__ == "__main__":
    import sys

    width = sys.argv[1] if "x" in sys.argv[1] else int(sys.argv[1])
    strategy = sys.argv[2] if len(sys.argv) > 2 else "standard"
    suffix = "" if strategy == "standard" else "_" + strategy
    if ALTERNATE:
        suffix += "_B"
    with (p.m.OUT / f"sun{width}_speed{suffix}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ping",
                "repeat",
                "ms",
                "clip",
                "streak_db",
                "selected_m",
                "sep_m",
                "profile_db",
                "el1",
                "el2",
                "fits",
            ]
        )
        w.writerows(benchmark(width, strategy))
