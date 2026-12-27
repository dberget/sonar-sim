"""Simultaneous coded sounders. Complex forward model and Metal pair search."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import torch

from aperture import coherent_predict, coherent_table, geometry
from bottom import bed
from lake3d import C, F
from link import Budget, legacy_snr
from stack import AREAS, Stack, levels, write
from waves import DF, FS, PASS, L, N, U
from wild import evaluate

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
BANDS = F + np.arange(-2, 3) * 30000
BIN = np.clip(np.floor((DF + 75000) / 30000), 0, 4)
ANGLES = np.deg2rad(np.arange(2, 60.001, 0.25))
Z = geometry(8, 120)
K = 2j * np.pi / C


@dataclass(frozen=True)
class Rig:
    code: str = "linear"
    span: int = 0
    shape: str = "flat"
    rx: str = "same"
    height: float = 5
    tilt: float = 20
    pings: int = 1

    def label(self):
        return f"{self.code}/{self.span}/{self.shape}/{self.rx}/{self.height}/{self.tilt}/{self.pings}"


def signals(code):
    u = 2 * U - 1
    curve = np.tan(0.65 * u) / np.tan(0.65)
    a = np.array([1])
    b = a
    for _ in range(5):
        a, b = np.r_[a, b], np.r_[a, -b]
    i = (U * 32).astype(int)
    # Each pair is frequency trajectory and phase code in radians.
    return {
        "linear": [(u, 0)],
        "down": [(-u, 0)],
        "opposed": [(u, 0), (-u, 0)],
        "relay": [(2 * u + 1, 0), (1 - 2 * u, 0)],
        "split": [(0.44 * u - 0.56, 0), (0.56 - 0.44 * u, 0)],
        "parallel": [(0.44 * u - 0.56, 0), (0.56 + 0.44 * u, 0)],
        "overlap": [(0.75 * u - 0.25, 0), (0.25 - 0.75 * u, 0)],
        "curved": [(curve, 0), (-curve, 0)],
        "sine": [(np.sin(6 * np.pi * U), 0), (-np.cos(8 * np.pi * U), 0)],
        "golay": [(u, np.pi * (a[i] < 0)), (u, np.pi * (b[i] < 0))],
        "hybrid": [(0.6 * curve - 0.4, 0), (0.4 - 0.6 * u, 0)],
        "triple": [(0.31 * u - 0.69, 0), (-0.31 * u, 0), (0.31 * curve + 0.69, 0)],
        "low": [(0.5 * u - 0.5, 0)],
        "high": [(0.5 * u + 0.5, 0)],
    }[code]


@lru_cache(None)
def spectra(name, code, height, offset, d, pings=1, *, rx_area=None, gates=()):
    f = F + DF[PASS]
    tx = Stack("PZT", 4.4, "filled", "light").solve(f, 0.1 * height / 1000)
    rx = Stack("PZT", 4.8 + offset, "epoxy", "light").solve(f, rx_area or AREAS[name])
    budget = Budget(name, tx_height=height / 1000)
    amp = 10 ** ((levels(budget, f, tx, rx, 1, d) - legacy_snr(d) - 6) / 20)
    phase = tx["velocity"] * rx["rvs"]
    env = np.sin(np.minimum(np.minimum(U, 1 - U) / 0.04, 1) * np.pi / 2) ** 2
    if gates:
        env = np.zeros_like(U)
        for start, width in gates:
            t = (U - start) / width
            env += np.sin(np.clip(np.minimum(t, 1 - t) / 0.1, 0, 1) * np.pi / 2) ** 2
    tones = signals(code)
    refs = []
    energy = 0
    for idx, (freq, phi) in enumerate(tones):
        if code == "relay":
            local = 2 * U - idx
            env = (
                np.sin(np.clip(np.minimum(local, 1 - local) / 0.04, 0, 1) * np.pi / 2)
                ** 2
            )
        x = env * np.exp(2j * np.pi * 75000 * np.cumsum(freq) / FS + 1j * phi)
        v = np.fft.fft(np.pad(x, (3072, 3072))) * PASS
        i = v.copy()
        i[PASS] *= tx["y"]
        w = np.vdot(v, i).real / (N * L)
        g = min(
            np.sqrt(8 / (len(tones) * pings * w)),
            140 / max(abs(np.fft.ifft(v))),
            0.85 / max(abs(np.fft.ifft(i))),
        )
        energy += w * g * g * pings
        v[PASS] *= g * amp * phase / abs(phase)
        refs.append(v / np.sqrt(N * L))
    return np.array(refs), energy


def cross(refs):
    if len(refs) == 1:
        return -np.inf, -np.inf
    y = refs / np.linalg.norm(refs, axis=1)[:, None]
    vals = [abs(np.fft.ifft(x.conj() * z)) * N for i, x in enumerate(y) for z in y[:i]]
    return 20 * np.log10(max(v[0] for v in vals)), 20 * np.log10(np.max(vals))


# Each frequency window sees the physical sum. QR projects that sum onto
# orthonormal filters so partially correlated transmissions cannot add free SNR.
def kernels(refs, j):
    idx = BIN == j
    q = np.linalg.qr(refs[:, idx].T)[0]
    prod = np.zeros((len(refs), len(refs), N), complex)
    prod[:, :, idx] = q.T.conj()[:, None, :] * refs[None, :, idx] * np.sqrt(5)
    return np.fft.fft(prod, axis=-1).astype("complex64")


def paths(rig, d, angle, z, tx, shift=0):
    # Phase center displacements tangential and normal to mounting face.
    t = angle - np.deg2rad(rig.tilt)
    sag = 0 * z
    if rig.shape in ("curve", "lenscurve"):
        sag = z * z / (2 * 0.26)
    if rig.shape == "stagger":
        sag = (-1.0) ** np.arange(len(z)) * 0.004

    def delta(pos, s):
        return (
            np.sqrt(
                d * d
                + pos**2
                + s**2
                - 2 * d * (np.sin(t)[..., None] * pos + np.cos(t)[..., None] * s)
            )
            - d
        )

    return delta(z, sag) + delta(tx, 0) + shift


def direct(rig, f, angle, z):
    t = angle - np.deg2rad(rig.tilt)
    local = 0 * z
    if rig.shape in ("curve", "lenscurve"):
        local = -np.arctan(z / 0.26)
    if rig.shape == "fan":
        local = np.deg2rad(10) * (-1.0) ** np.arange(len(z))
    return np.sinc(f / C * rig.height * 0.001 * np.sin(t))[..., None] * np.sinc(
        f / C * 0.003 * np.sin(t[..., None] - local)
    )


def interp(kernel, path):
    x = path * (FS / C)
    i = np.floor(x).astype(np.int32)
    return kernel[i % N] + (x - i) * (kernel[(i + 1) % N] - kernel[i % N])


def project(rig, d, j, bank, angle, z, offset):
    f = BANDS[j]
    nt = len(bank[0])
    out = np.zeros((*angle.shape, nt, len(z)), np.complex64)
    txs = np.linspace(-0.0005 * rig.span, 0.0005 * rig.span, nt)
    for t, tx in enumerate(txs):
        for pos, weight in (
            [(tx, 0.85), (tx + 0.016, np.sqrt(1 - 0.85**2) * 0.8)]
            if rig.shape == "mirror"
            else [(tx, 1)]
        ):
            path = paths(rig, d, angle, z, pos, offset)
            carrier = np.exp(-K * F * path) * weight
            for m in range(nt):
                for k, kern in enumerate(bank):
                    sl = slice(k, None, len(bank))
                    out[..., m, sl] += carrier[..., sl] * interp(
                        kern[m, t], path[..., sl]
                    )
    return out * direct(rig, f, angle, z)[..., None, :]


@lru_cache(None)
def bars(name, d, f, center, lens, focus=0, segments=2):
    # Integrate horizontal bars at the ping position and focus segment outputs.
    s, length = (1, 0.24) if name == "A" else (segments, 0.36)
    x = np.linspace(-1, 1, 1025)

    def bar(length, n, pos):
        u = (np.arange(96) + 0.5) * length / 96 - length / 2
        phase = (pos + u) ** 2 - 2 * x[:, None] * (pos + u)
        if lens:
            phase -= u * u
        return np.exp(-K * f * phase / (2 * d)).reshape(len(x), n, -1).mean(2)

    shift = 1.5 * d / C
    tx = bar(0.1, 1, center - shift)[:, 0]
    rx = bar(length, s, center + shift)
    index = np.argmin(abs(x - focus))
    w = rx[index].conj() / np.linalg.norm(rx[index])
    y = tx * (rx * w).sum(1) * np.sqrt(2 / segments)
    # Assume 1 dB total insertion loss for passive quadratic delay plates.
    return x, y * np.exp(-1j * np.angle(y[index])) * (10 ** (-1 / 20) if lens else 1)


def batch(
    rig, name, d, banks, seed, lateral=0, speed=0, jitter=0.0001, focus=0, power=1
):
    xyz, amp, truth, *_ = bed(torch.tensor([float(d)]), seed, 0.15, lateral=lateral)
    xyz = xyz.numpy().astype(float)
    r = np.linalg.norm(xyz, axis=-1)
    angle = np.arcsin(xyz[..., 2] / r)
    rng = np.random.default_rng(seed + 50000)
    offset = 2 * (r - d) + rng.uniform(-1, 1, (128, 1)) * C / 300000
    amp = amp.numpy()
    amp = amp[..., 0] + 1j * amp[..., 1]
    z = Z + rng.normal(0, 0.0001, len(Z))
    skew = rng.normal(0, np.deg2rad(3), (128, 1, len(z)))
    gain = 10 ** (rng.normal(0, 0.6, len(z)) / 20)
    timing = rng.normal(0, 100e-9, len(z))
    coupling = 10 ** (-28 / 20) * np.exp(1j * rng.normal(0, np.pi, len(z)))
    result = []
    times = (np.arange(rig.pings) - (rig.pings - 1) / 2) * 0.06
    errors = rng.normal(0, jitter, len(times)) if len(times) > 1 else [0]
    for j, bank in enumerate(banks):
        wave = project(rig, d, j, bank, angle, z, offset[..., None])
        along = np.zeros_like(r, dtype=complex)
        for dt, err in zip(times, errors):
            grid, bar = bars(
                name, d, BANDS[j], dt * 1.5, rig.shape in ("lens", "lenscurve"), focus
            )
            w = np.interp(xyz[..., 0], grid, bar) * np.exp(-2 * K * BANDS[j] * err)
            if speed and dt:
                # Approximate motion within each 30 kHz subband.
                w[:, -1] *= np.exp(-2 * K * BANDS[j] * speed * dt) * np.sinc(
                    60000 * speed * dt / C
                )
            along += w
        wave *= ((amp * along) * (400 / d**2 / np.sqrt(rig.pings)))[..., None, None]
        y = np.stack([wave[:, :-1].sum(1), wave[:, -1]])
        original = y.copy()
        y[..., 1:] += coupling[1:] * original[..., :-1]
        y[..., :-1] += coupling[:-1] * original[..., 1:]
        y *= gain * np.exp(1j * (skew + 2 * np.pi * (BANDS[j] - F) * timing))
        result.append(y.reshape(2, 128, -1))
    a, b = np.stack(result, 2)
    noise = (rng.normal(size=a.shape) + 1j * rng.normal(size=a.shape)) * np.sqrt(
        5 * 10**-2.5 / 2
    )
    return a * np.sqrt(power), b * np.sqrt(power), noise, truth.numpy().flatten()


def trial(rig, name, d, seeds, cases, *, raw=False):
    pairs = [
        spectra(name, rig.code, rig.height, o, d, rig.pings)
        for o in ([0] if rig.rx == "same" else [-0.35, 0.35])
    ]
    refs, energy = pairs[0]
    banks = [[kernels(r, j) for r, _ in pairs] for j in range(5)]
    steer = np.stack(
        [
            project(rig, d, j, b, ANGLES, Z, 0).reshape(len(ANGLES), -1)
            for j, b in enumerate(banks)
        ]
    )
    lookup = coherent_table(
        d, Z, DEVICE, 150000, True, tilt=np.deg2rad(rig.tilt), steering=steer
    )
    zero, peak = cross(refs)
    for tag, kw in cases.items():
        samples = [batch(rig, name, d, banks, s, **kw) for s in seeds]
        a, b, n, y = (np.concatenate(x) for x in zip(*samples))
        stats = []
        for strength in (0, np.sqrt(10), 1, 10**-0.25):
            iq = n + a + b * strength
            x = torch.tensor(
                np.stack([iq.real, iq.imag], -1), device=DEVICE, dtype=torch.float32
            )
            pred = torch.cat(
                [
                    coherent_predict(block, lookup, 1, diagnostics=True)
                    for block in x.split(128)
                ]
            )
            stats.append(pred.cpu().numpy())
        diagnostics = np.stack(stats).transpose(2, 0, 1)
        # Extra orthogonal coordinates carry thermal noise even for silent TX.
        # Match the expected energy penalty to the one-source receiver.
        diagnostics[4] -= 5 * len(Z) * (len(refs) - 1)
        if raw:
            yield diagnostics, y, energy
            continue
        scores = evaluate(diagnostics, y, (5, 0.015, 0.12, False), distance=d)
        yield dict(
            design=name,
            rig=rig.label(),
            distance=d,
            case=tag,
            n=len(y),
            mj=energy,
            zero_db=zero,
            peak_db=peak,
            **scores,
        )


def options():
    base = Rig()
    yield base
    for code in (
        "opposed",
        "split",
        "parallel",
        "overlap",
        "curved",
        "sine",
        "golay",
        "hybrid",
        "triple",
    ):
        for span in (16, 80):
            yield Rig(code, span)
    for shape in ("curve", "fan", "stagger", "mirror", "lens", "lenscurve"):
        for head in (base, Rig("opposed", 80)):
            yield replace(head, shape=shape)
    for head in (base, Rig("opposed", 80), Rig("hybrid", 16)):
        yield replace(head, rx="mixed")
        yield replace(head, pings=3)
        yield replace(head, height=9, tilt=15)
        yield replace(head, shape="lenscurve", rx="mixed", pings=3)
    for code in ("low", "high"):
        yield Rig(code)
    yield Rig("split", 80, "fan", "mixed", 9, 15, 3)


def run():
    print(DEVICE)
    data = []
    for i, h in enumerate(options()):
        for name in "AB":
            data.extend(trial(h, name, 40, range(51000, 51002), {"center": {}}))
        print(i, h.label(), [(x["nominal"], x["weak"], x["false"]) for x in data[-2:]])
        write("results/sim_screen.csv", data)


if __name__ == "__main__":
    run()
