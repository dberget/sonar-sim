"""Full-element model of a rotating forward sonar. See ELEMENTS468.md."""

import ctypes as ct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import lvs34_view as s

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FS = 118400.0
BINS = 8192
ANGLE = np.deg2rad(np.arange(0, 112.51, 0.15))
RANGE = np.arange(0.25, 47.5, 0.025)
FREQ = np.ascontiguousarray(s.FREQ)
C = s.C


def layout(cross=8, gap_mm=2, length_mm=146):
    # Positive z is down and +y is forward. Three parallel planes with configurable gaps.
    u = ((np.arange(s.N) + 0.5) / s.N - 0.5) * (length_mm / 1000)
    arrays = []
    for angle, depth in [(cross, -gap_mm / 1000), (0.0, 0.0), (-cross, gap_mm / 1000)]:
        angle = np.deg2rad(angle)
        a = u * np.cos(angle)
        arrays.append(
            np.stack(
                [u * np.sin(angle), (depth - a) / np.sqrt(2), (depth + a) / np.sqrt(2)],
                1,
            )
        )
    return np.concatenate(arrays)


def points(chunks, rpm):
    xyz = np.concatenate([p for p, w, k in chunks])
    w = np.concatenate([w for p, w, k in chunks])
    x, y, z = xyz.T
    r = np.linalg.norm(xyz, axis=1)
    omega = rpm * np.pi / 30
    yaw = 2 * r * omega / C
    xx = x * np.cos(yaw) - y * np.sin(yaw)
    yy = y * np.cos(yaw) + x * np.sin(yaw)
    angles = np.arctan2(z, y)
    # Half-power combined transmit and receive fan at +/-10 deg when stopped.
    fan = 2 ** (
        -0.25 * (np.arcsin(x / r) ** 2 + np.arcsin(xx / r) ** 2) / np.deg2rad(10) ** 2
    )
    w = w * fan * (angles <= np.deg2rad(112.5))
    loss = 0.22e-6 * (FREQ / 1000) ** 2
    amp = (
        w[:, None]
        * (10 / r[:, None]) ** 2
        * 10 ** (-2 * loss * r[:, None] / 20)
        * np.sqrt(s.POWER / 500.0)
    )
    return np.column_stack((xx, yy, z, r, amp))


def parallel(fn, count, *args):
    fn.restype = None
    fn.argtypes = [ct.c_int] * 4 + [ct.c_double] * 3 + [ct.c_void_p] * (len(args) - 5)
    assert all(x.flags.c_contiguous for x in args[5:])
    call = (*args[:5], *(x.ctypes.data for x in args[5:]))
    edges = np.linspace(0, count, 9, dtype=int)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: fn(int(edges[i]), int(edges[i + 1]), *call), range(8)))


def build(folder, source="element_echo.cpp"):
    p = Path(folder) / "echo.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(ROOT / source),
            "-o",
            str(p),
        ],
        check=True,
    )
    return ct.CDLL(str(p))


def record(lib, arr, scene, rpm, errors=True, noise_seed=468):
    assert arr.shape == (468, 3) and scene.ndim == 2 and scene.shape[1] == 9
    assert arr.dtype == scene.dtype == FREQ.dtype == np.float64 and FREQ.shape == (5,)
    raw = np.zeros((468, BINS, 5), np.complex64)
    parallel(
        lib.collect,
        len(arr),
        len(scene),
        BINS,
        FS,
        C,
        rpm * np.pi / 30,
        FREQ,
        arr,
        scene,
        raw,
    )
    # Approximate matched-filter envelope of five independent Gaussian subbands.
    h = np.exp(-0.5 * (np.fft.fftfreq(BINS, 1 / FS) / 13000) ** 2)
    h /= h.mean()
    rng = np.random.default_rng(468)
    gains = 10 ** (rng.normal(0, 0.4, (468, 1, 1)) / 20) * np.exp(
        1j * np.deg2rad(rng.normal(0, 3, (468, 1, 1)))
    )
    rng = np.random.default_rng(noise_seed)
    for i in range(0, 468, 12):
        q = raw[i : i + 12]
        if errors:
            q *= gains[i : i + 12]
            q += 2.0e-5 * (rng.normal(size=q.shape) + 1j * rng.normal(size=q.shape))
        q[:] = np.fft.ifft(np.fft.fft(q, axis=1) * h[None, :, None], axis=1)
    return raw


def focus(lib, arr, raw, rpm, angles=ANGLE, ranges=RANGE, bands=False, taper=0.0):
    assert arr.shape == (468, 3) and raw.shape == (468, BINS, 5)
    assert (
        arr.dtype == angles.dtype == ranges.dtype == np.float64
        and raw.dtype == np.complex64
    )
    assert FREQ.shape == (5,) and FREQ.dtype == np.float64
    assert angles.ndim == ranges.ndim == 1
    p = np.zeros((len(angles), len(ranges), 5), np.float32)
    parallel(
        lib.focus,
        len(angles),
        len(ranges),
        BINS,
        FS,
        C,
        rpm * np.pi / 30,
        FREQ,
        arr,
        raw,
        angles,
        ranges,
        1 + taper * np.cos(2 * np.pi * ((np.arange(468) % 156 + 0.5) / 156 - 0.5)),
        p,
    )
    return p if bands else p.mean(axis=-1)


def render(power):
    xx = np.linspace(-10, 150, 2001) * s.FT
    zz = np.linspace(0, 25, 501)[:, None] * s.FT
    r = np.hypot(xx, zz)
    theta = np.arctan2(zz, xx)
    i = (theta - ANGLE[0]) / (ANGLE[1] - ANGLE[0])
    j = (r - RANGE[0]) / (RANGE[1] - RANGE[0])
    a = i.astype(int).clip(0, len(ANGLE) - 2)
    b = j.astype(int).clip(0, len(RANGE) - 2)
    vi = i - a
    vj = j - b
    val = (1 - vi) * ((1 - vj) * power[a, b] + vj * power[a, b + 1]) + vi * (
        (1 - vj) * power[a + 1, b] + vj * power[a + 1, b + 1]
    )
    return (
        np.sqrt(val.clip(min=0))
        * (r / 10) ** 1.15
        * 10 ** (0.04 * r / 20)
        * (theta <= ANGLE[-1])
        * (r >= 0.25)
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    chunks = s.lake()
    with tempfile.TemporaryDirectory() as td:
        lib = build(td)
        for rpm, cross in [(0, 8), (10, 8), (20, 8), (0, 0), (0, 16)]:
            arr = layout(cross)
            raw = record(lib, arr, points(chunks, rpm), rpm)
            print("recorded", rpm, cross, raw.shape, flush=True)
            p = focus(lib, arr, raw, rpm)
            np.save(OUT / f"echo468_{rpm}_{cross}.npy", p)
            print(
                "focused",
                rpm,
                cross,
                np.percentile(render(p), [50, 90, 95, 99, 99.9]),
                flush=True,
            )
