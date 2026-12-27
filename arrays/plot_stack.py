"""Fixed-voltage stack comparison including extra mapping bands."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stack import AREAS, Stack, write

f = np.arange(200000.0, 901000.0, 1000.0)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
rows = []
for material, thickness, front, color in [
    ("PZT", 4.4, "filled", "#137268"),
    ("1-3", 3.3, "epoxy", "#b84a18"),
]:
    for face, ls in [(front, "-"), ("bare", ":")]:
        s = Stack(material, thickness, face, "light")
        tx = s.solve(f, AREAS["TX"])
        rx = s.solve(f, AREAS["A"])
        # On-axis far-field proxy from aperture velocity and frequency.
        level = 20 * np.log10(abs(f * tx["velocity"] * rx["rvs"]))
        level -= level[255]
        label = f"{material} · {face}"
        x = f / 1000
        axes[0].plot(x, abs(tx["zin"]), ls, color=color, label=label)
        axes[1].plot(x, 20 * np.log10(abs(rx["rvs"])) - 120, ls, color=color)
        axes[2].plot(x, level, ls, color=color)
        for khz in [200, 270, 330, 380, 425, 455, 485, 530, 630, 690, 750, 870]:
            k = khz - 200
            rows.append(
                {
                    "material": material,
                    "face": face,
                    "khz": khz,
                    "tx_ohm": abs(tx["zin"][k]),
                    "relative_echo_db": level[k],
                }
            )
for i, (ax, title, unit) in enumerate(
    zip(
        axes,
        ["TX impedance magnitude", "A · loaded RX sensitivity", "A · two-way response"],
        ["Ω", "dB re 1 V/µPa", "dB relative to 455 kHz"],
    )
):
    ax.set_xlim((200, 900) if i == 2 else (350, 560))
    ax.set_ylabel(unit)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.grid(alpha=0.18)
    ax.axvspan(380, 530, color="#aac5e9", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False
)
fig.text(
    0.045,
    0.02,
    "1-D model, light backing, fixed voltage. Shading marks the 380–530 kHz sweep. Responses outside it are exploratory. Water absorption excluded.",
    color="#42536b",
)
fig.tight_layout(rect=(0, 0.065, 1, 0.9))
fig.savefig("results/stack.png", dpi=150)
write("results/stack_bands.csv", rows)
