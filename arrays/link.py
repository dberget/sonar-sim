"""Freshwater link budget and element model. All dB pressures reference 1 uPa."""

import csv
from dataclasses import dataclass
from math import log10, pi, sqrt
from pathlib import Path

import numpy as np
import torch

from lake3d import C, F, mul, phasor


def db(power):
    return 10 * log10(power)


def absorption(hz, temp):
    # Francois-Garrison pure-water term, shallow water, dB/km
    if not 0 <= temp <= 20:
        raise ValueError("Use 0–20 C")
    a = 4.937e-4 - 2.59e-5 * temp + 9.11e-7 * temp**2 - 1.50e-8 * temp**3
    return a * (hz / 1000) ** 2


def legacy_snr(distance):
    # Original isolated upper target, nominal unsegmented channel.
    return 25 + db(0.15**2) - 40 * log10(distance / 20)


@dataclass(frozen=True)
class Budget:
    design: str
    watts: float = 20
    temp: float = 15
    efficiency: float = 0.15
    aperture_eff: float = 0.55
    tx_height: float = 0.0035
    rx_height: float = 0.003
    width: float = 120000  # full one-way -3 dB width, both TX and RX
    ambient: float = 35  # dB re uPa^2/Hz at element
    amp_nv: float = 5.5  # input referred, including feedback networks
    resistance: float = 300  # real part at resonance, ohm
    gain_db: float = 60
    adc_snr: float = 70
    rvs_offset: float = 0
    pulse: float = 0.001
    ts: float = -55
    loss: float = 2  # residual installation loss, two-way

    def rvs(self):
        return (-197 if self.design == "A" else -199) + self.rvs_offset

    def directivity(self):
        return db(4 * pi * 0.10 * self.tx_height * self.aperture_eff / (C / F) ** 2)

    def source(self):
        return 170.8 + db(self.watts * self.efficiency) + self.directivity()

    def noise(self):
        # One-sided white PSD. 3.3 Vpp full scale, 3 MS/s ADC.
        adc_v = 3.3 / (2 * sqrt(2)) * 10 ** (-(self.adc_snr + self.gain_db) / 20)
        v2 = (
            (self.amp_nv * 1e-9) ** 2
            + 4 * 1.380649e-23 * (273.15 + self.temp) * self.resistance
            + adc_v**2 / 1.5e6
        )
        electrical = db(v2) - self.rvs()
        return electrical, db(10 ** (electrical / 10) + 10 ** (self.ambient / 10))

    def loss_db(self, distance, hz=F):
        return (
            40 * log10(distance)
            + 2 * distance * absorption(hz, self.temp) / 1000
            + self.loss
        )

    def snr(self, distance):
        return (
            self.source()
            - self.loss_db(distance)
            + self.ts
            - self.noise()[1]
            + db(self.pulse)
        )

    def gain(self, distance):
        return self.snr(distance) - legacy_snr(distance)

    def required(self, distance, extra):
        return self.watts * 10 ** ((extra - self.gain(distance)) / 10)

    def response_db(self, distance, hz):
        # Two cascaded resonances after common phase calibration.
        return (
            -2 * db(1 + (2 * (hz - F) / self.width) ** 2)
            + self.loss_db(distance)
            - self.loss_db(distance, hz)
        )


class Array:
    """One fixed, imperfect realization per batch. Nominal steering stays unchanged."""

    def __init__(self, budget, z, segments, seed, distances, n, bw):
        self.b = budget
        self.s = segments
        self.distances = distances
        self.n = n
        self.bw = bw
        rng = np.random.default_rng(seed)

        def draw(*shape):
            return z.new_tensor(rng.standard_normal(shape))

        self.z = z + draw(len(z)) * 0.0001
        self.level = 10 ** (draw(segments, len(z)) * 0.6 / 20)
        self.timing = draw(segments, len(z)) * 100e-9
        self.coupling = phasor(draw(segments, len(z)) * pi) * 10 ** (-28 / 20)
        self.offset = draw(segments, len(z)) * 5000

    def filter_points(self, wave, v, j, f):
        b = self.b
        hz = F + (j - 2) * self.bw / 5
        pattern = torch.sinc(b.tx_height * f * v / C) * torch.sinc(
            b.rx_height * f * v / C
        )
        # Normalize to the reference bed and the original channel noise.
        # Do not let a different target strength turn up the bed with it.
        levels = [
            b.gain(d) - (b.ts + 55) + b.response_db(d, hz) for d in self.distances
        ]
        scale = 10 ** (wave.new_tensor(levels).repeat_interleave(self.n) / 20) * sqrt(
            self.s
        )
        return wave * (pattern * scale[:, None])[..., None, None]

    def channels(self, iq, j):
        b = self.b
        x = iq.unflatten(2, (self.s, len(self.z)))
        # Nearest vertical neighbors only, with no wrap-around.
        left = torch.cat([torch.zeros_like(x[:, :, :, :1]), x[:, :, :, :-1]], 3)
        right = torch.cat([x[:, :, :, 1:], torch.zeros_like(x[:, :, :, :1])], 3)
        x = x + mul(left + right, self.coupling)
        df = (j - 2) * self.bw / 5
        response = (
            (1 + (2 * df / b.width) ** 2)
            / (1 + (2 * (df - self.offset) / b.width) ** 2)
        ).sqrt()
        mismatch = (
            phasor(2 * pi * df * self.timing) * (self.level * response)[..., None]
        )
        return mul(x, mismatch).flatten(2, 3)


def tables(out=Path("results")):
    with (out / "link.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["design", "range_m", "temp_c", "ambient_db", "target_db", "pulse_w", "efficiency", "rvs_db", "sl_db", "di_db", "absorption_2way_db", "total_loss_db", "electronics_db_hz", "total_db_hz", "snr_db", "legacy_db", "extra_db", "need_9_w", "need_12_w"]
        )
        for name in ("A", "B"):
            for d in (25, 40):
                for temp in (5, 15, 20):
                    for ambient in (25, 35, 45):
                        for ts in (-45, -55, -65):
                            for efficiency in (0.05, 0.15, 0.30):
                                b = Budget(
                                    name,
                                    temp=temp,
                                    ambient=ambient,
                                    ts=ts,
                                    efficiency=efficiency,
                                )
                                w.writerow(
                                    [
                                        name,
                                        *np.round(
                                            [
                                                d,
                                                temp,
                                                ambient,
                                                ts,
                                                b.watts,
                                                efficiency,
                                                b.rvs(),
                                                b.source(),
                                                b.directivity(),
                                                2 * d * absorption(F, temp) / 1000,
                                                b.loss_db(d),
                                                *b.noise(),
                                                b.snr(d),
                                                legacy_snr(d),
                                                b.gain(d),
                                                b.required(d, 9),
                                                b.required(d, 12),
                                            ],
                                            4,
                                        ),
                                    ]
                                )
    with (out / "rx_cost.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["design", "mode", "channels", "adc_qty", "quad_amp_qty", "discrete_usd", "discrete_100pc_rates_usd", "afe8_qty", "afe_usd"]
        )
        for name, s in [("A", 1), ("B", 2)]:
            for sides in (1, 2):
                n = 12 * s * sides
                q = 3 * n // 4
                adc = 5.795 if n < 25 else 5.3668
                amp = 3.57 if q < 10 else 2.684 if q < 25 else 2.4628
                w.writerow(
                    [
                        name,
                        "one-bank" if sides == 1 else "both",
                        n,
                        n,
                        q,
                        round(n * adc + q * amp, 2),
                        round(n * 4.896 + q * 2.2195, 2),
                        (n + 7) // 8,
                        round(((n + 7) // 8) * 148.38, 2),
                    ]
                )


if __name__ == "__main__":
    tables()
    for name in ("A", "B"):
        b = Budget(name)
        print(name, b.source(), b.noise(), b.snr(40), b.gain(40), b.required(40, 12))
