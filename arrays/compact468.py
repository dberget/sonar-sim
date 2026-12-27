"""Shorter-pitch check using both the noisy lake and sampled pair."""

import csv
import tempfile

import numpy as np

import elements468 as m
from compare468 import levels
from spin468 import RPM, scene
from verify468 import pairs

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td, (m.OUT / "compact468.csv").open("w") as f:
        lib = m.build(td)
        writer = csv.writer(f)
        writer.writerow(
            [
                "length_mm",
                "rpm",
                "azimuth_deg",
                "method",
                "dip_db",
                "separation_cm",
                "sidelobe_db",
                "worst_grid_dip_db",
                "peak_db",
            ]
        )
        chunks = scene(m.s.lake(), 0)
        for length in (136, 124):
            arr = m.layout(2, 2, length)
            raw = m.record(lib, arr, m.points(chunks, RPM), RPM, noise_seed=560)
            p = m.focus(lib, arr, raw, RPM)
            del raw
            np.save(m.OUT / f"compact{length}.npy", p)
            print(length, levels(m.render(p)), flush=True)
            for rpm, az in [(0, 0), (10, 0), (0, 5)]:
                for row, _ in pairs(lib, arr, rpm, az):
                    writer.writerow([length] + row)
                f.flush()
