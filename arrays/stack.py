"""Normal-incidence thickness-mode plate, matching stack and electrical port."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lake3d import F
from link import Budget

WATER = 1.5e6
EPS = 8.8541878e-12
GRID = np.linspace(380000, 530000, 151)
AREAS = {"TX": 100 * 3.5e-6, "A": 240 * 3e-6, "B": 180 * 3e-6}


@dataclass(frozen=True)
class Material:
    speed: float
    z: float
    kt: float
    eps_s: float
    qm: float
    loss: float


MATS = {
    "PZT": Material(4400, 34.32, 0.45, 1100, 85, 0.014),
    "1-3": Material(3650, 15, 0.62, 480, 30, 0.02),
}
# Face layers from plate to water. Impedance in MRayl, speed in m/s, Q.
FACES = {
    "bare": [],
    "epoxy": [(3, 2500, 40)],
    "filled": [(6, 2900, 35)],
    "dual": [(9, 3200, 35), (3, 2500, 40)],
}
BACKS = {"light": 0.5, "resin": 3, "heavy": 8}
LOAD = 1 / 100000
SHUNT = 100e-12


def face(f, kind, skin=0.0004, scale=1.0):
    """Cascade pressure/velocity transmission lines from water back to ceramic."""
    p = np.full_like(f, WATER, dtype=complex)
    v = np.ones_like(p)
    layers = [(z, c, q, scale * c / (4 * F)) for z, c, q in FACES[kind]]
    layers.append((1.7, 1650, 25, skin))
    for z, c, q, t in reversed(layers):
        phase = 2 * np.pi * f * t / c * (1 - 0.5j / q)
        a, b = np.cos(phase), 1j * np.sin(phase)
        p, v = a * p + b * z * 1e6 * v, b * p / (z * 1e6) + a * v
    return p / v, 1 / v


@dataclass(frozen=True)
class Stack:
    material: str | Material
    thickness: float  # mm
    front: str
    back: str

    def solve(self, f, area, scale=1.0):
        """RMS phasors, e^(jwt), outward displacement positive at both ports.
        T=cD*S-h*D, V=t*D/eps-h*(u_front+u_back). SI units.
        """
        m = MATS[self.material] if isinstance(self.material, str) else self.material
        t = self.thickness * 0.001
        eps = EPS * m.eps_s
        w = 2 * np.pi * np.asarray(f, dtype=float)
        c = m.speed * m.z * 1e6
        h = m.kt * np.sqrt(c / eps)
        stiffness = c * (1 + 1j / m.qm)
        k = w / m.speed / np.sqrt(1 + 1j / m.qm)
        zf, transfer = face(np.asarray(f), self.front, scale=scale)
        zb = BACKS[self.back] * 1e6
        off = stiffness * k / np.sin(k * t)
        diag = off * np.cos(k * t)
        a = diag + 1j * w * zf
        b = diag + 1j * w * zb
        det = a * b - off**2
        # Front and rear compliance for equal outward tractions.
        gf = (b - off) / det
        gb = (a - off) / det
        displacement_charge = 1 / (t / eps - h * h * (gf + gb))  # D/V
        c0 = eps * area / t
        y = 1j * w * area * displacement_charge + w * c0 * m.loss
        velocity = 1j * w * gf * h * displacement_charge * transfer
        radiated = area * WATER * abs(velocity) ** 2
        # Blocked incident traction is twice incident pressure times transfer.
        external = LOAD + 1j * w * SHUNT
        rvs = 2 * area * velocity / (y + external)  # V/Pa, by reciprocity
        return {
            "y": y,
            "c0": c0,
            "forward": radiated,
            "eta": radiated / y.real,
            "rvs": rvs,
            "zin": 1 / y,
            "zloaded": 1 / (y + external),
            "velocity": velocity,
        }


def drive(tx, watts, ratio=1):
    """Ideal voltage source, secondary/primary ratio. Enforce entire sweep."""
    conductance = tx["y"].real.mean()
    vrms = min(
        np.sqrt(watts / conductance), 70 * ratio, 1.7 / (ratio * abs(tx["y"]).max())
    )
    return vrms, vrms**2 * conductance


def levels(b, f, tx, rx, volt, d=40):
    """Per-channel SNR, same reference pulse energy density as link.py."""
    sl = 170.8 + b.directivity() + 10 * np.log10(volt**2 * tx["forward"] * (f / F) ** 2)
    sensitivity = 20 * np.log10(abs(rx["rvs"])) - 120
    adc = 3.3 / (2 * np.sqrt(2)) * 10 ** (-(b.adc_snr + b.gain_db) / 20)
    vn2 = (
        (b.amp_nv * 1e-9) ** 2
        + 4 * 1.380649e-23 * (273.15 + b.temp) * rx["zloaded"].real
        + adc**2 / 1.5e6
    )
    noise = 10 * np.log10(10 ** (b.ambient / 10) + vn2 * 10 ** (-sensitivity / 10))
    return sl - b.loss_db(d, f) + b.ts - noise + 10 * np.log10(b.pulse)


def evaluate(st, design):
    tx = st.solve(GRID, AREAS["TX"])
    rx = st.solve(GRID, AREAS[design])
    watts = 80 if design == "A" else 40
    volt, power = drive(tx, watts)
    ratio = np.sqrt(1.7 / (70 * abs(tx["y"]).max()))
    ideal, matched = drive(tx, watts, ratio)
    snr = levels(Budget(design), GRID, tx, rx, volt)
    center = len(GRID) // 2
    z = tx["zin"][center]
    r = rx["zin"][center]
    return {
        "design": design,
        "material": st.material,
        "thickness_mm": st.thickness,
        "face": st.front,
        "back": st.back,
        "tx_nf": tx["c0"] * 1e9,
        "rx_nf": rx["c0"] * 1e9,
        "tx_r": z.real,
        "tx_x": z.imag,
        "rx_r": r.real,
        "rx_x": r.imag,
        "tx_min_ohm": min(abs(tx["zin"])),
        "tx_max_ohm": max(abs(tx["zin"])),
        "rvs_db": 20 * np.log10(abs(rx["rvs"][center])) - 120,
        "eff_pct": 100 * tx["forward"].mean() / tx["y"].real.mean(),
        "vrms": volt,
        "peak_band_arms": volt * max(abs(tx["y"])),
        "direct_w": power,
        "ideal_ratio": ratio,
        "ideal_w": matched,
        "mean_snr_db": 10 * np.log10(np.mean(10 ** (snr / 10))),
        "floor_db": snr.min(),
        "ripple_db": np.ptp(snr),
        "ideal_floor_db": snr.min() + 20 * np.log10(ideal / volt),
    }


def sweep():
    for name in MATS:
        for thickness in np.arange(42, 54) if name == "PZT" else np.arange(28, 42):
            for face_name in FACES:
                for backing in BACKS:
                    for design in "AB":
                        yield evaluate(
                            Stack(name, thickness / 10, face_name, backing), design
                        )


def write(path, data):
    with Path(path).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        for row in data:
            w.writerow(
                {
                    k: round(float(v), 5) if not isinstance(v, str) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    data = list(sweep())
    write("results/stacks.csv", data)
    for design in "AB":
        for mat in MATS:
            group = [s for s in data if s["material"] == mat and s["design"] == design]
            for metric in ("floor_db", "ideal_floor_db"):
                print(
                    metric,
                    {
                        k: round(float(v), 2) if not isinstance(v, str) else v
                        for k, v in max(group, key=lambda s: s[metric]).items()
                    },
                )
