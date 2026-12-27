"""Matched before/after view and three finite-body fish videos."""

import numpy as np
from PIL import Image, ImageDraw

from fish_motion import CACHE, ROOT, SCENES
from hybrid_videos import AQUA, INK, font, palette
from truth_videos import movie


def comparison():
    panels = np.load(CACHE / "compare_hold.npy")
    fig = Image.new("RGB", (1600, 792), "#091422")
    d = ImageDraw.Draw(fig)
    d.text((50, 21), "Forward sonar   /   Boulders", font=font(32, True), fill=INK)
    d.text(
        (1550, 28),
        "Same simulated ping    •    Same gain    •    Feet",
        font=font(22, False),
        fill=AQUA,
        anchor="ra",
    )
    for i, data in enumerate(panels):
        y = 133 + 350 * i
        d.text(
            (50, y - 58),
            [
                "Before   /   Bottom echo appears above the bed",
                "After   /   Deep-angle rejection enabled",
            ][i],
            font=font(23, True),
            fill=INK,
        )
        pix = palette[np.uint8(255 * np.clip((data + 88) / 47, 0, 1))]
        fig.paste(
            Image.fromarray(pix).resize((1490, 240), Image.Resampling.BILINEAR), (55, y)
        )
        for x in range(0, 151, 10):
            d.text(
                (55 + (x + 10) * 1490 / 160, y - 6),
                str(x),
                font=font(16, False),
                fill=INK,
                anchor="ms",
            )
        for z in range(0, 26, 5):
            d.text(
                (46, y + z * 240 / 25),
                str(z),
                font=font(16, False),
                fill=INK,
                anchor="rm",
            )
        for l, r, z, col in [(20, 40, 10, "#f6a5ee"), (90, 102, 17, AQUA)]:
            d.rectangle(
                [
                    55 + (l + 10) * 1490 / 160,
                    y,
                    55 + (r + 10) * 1490 / 160,
                    y + z * 240 / 25,
                ],
                outline=col,
                width=2,
            )
    d.text(
        (56, 746),
        "Pink box    /    Streak test area",
        font=font(20, True),
        fill="#f6a5ee",
    )
    d.text(
        (1545, 746),
        "Teal box    /    All three modeled fish",
        font=font(20, True),
        fill=AQUA,
        anchor="ra",
    )
    fig.save(ROOT / "correction.png")


if __name__ == "__main__":
    comparison()
    movie("centered", ["hold"], False, True)
    movie("layouts", ["hold"], True, True)
    movie("sweep", SCENES, True, True)
