"""Pass calculated, phase-equalized stack spectra to the existing paired GPU trial."""

import numpy as np
import torch

from aperture import coherent_predict, coherent_table, geometry, summarize
from link import Budget
from link_trials import simulate
from stack import AREAS, GRID, Stack, drive, levels, write


class Spectrum(Budget):
    def response_db(self, distance, hz):
        return np.interp(hz, GRID, self.spectrum) - self.snr(distance)


def trial():
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    r = torch.tensor([40.0], device=device)
    z = geometry(12, 160)
    lookup = coherent_table(40, z, device, 150000, True)
    for name in "AB":
        for st in (
            Stack("PZT", 4.4, "filled", "light"),
            Stack("1-3", 3.3, "epoxy", "light"),
        ):
            tx = st.solve(GRID, AREAS["TX"])
            rx = st.solve(GRID, AREAS[name])
            b = Spectrum(name)
            v0, _ = drive(tx, 80)
            b.spectrum = levels(b, GRID, tx, rx, v0)
            samples = [
                simulate(r, seed, name, r.new_tensor(z), 150000, 40, False, b)
                for seed in range(16500, 16508)
            ]
            bed, point, noise, truth = (torch.cat(x) for x in zip(*samples))
            for ratio, loss in [(1, 0), (1, 6), (1, 9), (2, 0), (2, 3), (2, 6)]:
                v, power = drive(tx, 80 if name == "A" else 40, ratio)
                scores = []
                for flat in (False, True):
                    iq = noise + (bed if flat else bed + point) * (v / v0) * 10 ** (
                        -loss / 20
                    )
                    pred = torch.cat(
                        [coherent_predict(chunk, lookup, 1) for chunk in iq.split(128)]
                    )
                    scores.append(
                        summarize(
                            pred.cpu().numpy(), truth.cpu().numpy(), 40, True, flat
                        )
                    )
                yield {
                    "design": name,
                    "material": st.material,
                    "ratio": ratio,
                    "electrical_w": power,
                    "extra_loss_db": loss,
                    "both_pct": scores[0][3],
                    "false_pct": scores[1][1],
                }


if __name__ == "__main__":
    write("results/stack_trials.csv", list(trial()))
