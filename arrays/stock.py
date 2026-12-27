"""Manufacturing, coupon loading and tolerance checks for the stack study."""

from math import ceil

import numpy as np

from stack import AREAS, GRID, F, Material, Stack, evaluate, write


def coupon():
    # Free-edge sensitivity case, not a second measured material.
    strip = Material(3400, 26.52, 0.55, 1100, 85, 0.014)
    rows = []
    f = np.arange(250000, 701000, 1000)
    for material in ["PZT", "strip_limit", "1-3"]:
        for thickness, width in [(3.5, 2), (5, 3)] if material != "1-3" else [(3.3, 2)]:
            for front in ["bare", "epoxy"]:
                st = Stack(
                    strip if material == "strip_limit" else material,
                    thickness,
                    front,
                    "light",
                )
                rx = st.solve(f, 45 * width * 1e-6)
                tx = st.solve(f, 135 * width * 1e-6)
                i = np.argmin(abs(rx["zin"]))
                k = np.argmin(abs(f - F))
                y = tx["y"][k]
                rows.append(
                    {
                        "model": material,
                        "mm": thickness,
                        "width": width,
                        "face": front,
                        "minimum_khz": f[i] / 1000,
                        "rx_c0_pf": rx["c0"] * 1e12,
                        "tx_parallel_r": 1 / y.real,
                        "tx_parallel_pf": y.imag / (2 * np.pi * F) * 1e12,
                        "rx_r": rx["zin"][k].real,
                        "rx_x": rx["zin"][k].imag,
                        "rx_static_pf": 11000 * width / 45
                        if thickness == 3.5
                        else 8200 * width / 45
                        if thickness == 5
                        else np.nan,
                    }
                )
    return rows


def cost():
    # Prices other than the 45 mm ceramics are scenario inputs, not offers.
    rows = []
    for name, channels in [("A", 12), ("B", 24)]:
        for mat, price, tiles, per in [
            ("ceramic 5mm", 26.07, 6 if name == "A" else 5, 12),
            ("ceramic 3.5mm", 39.57, 6 if name == "A" else 5, 12),
            ("composite 100mm", 250, 3 if name == "A" else 2, 28),
        ]:
            # TX cut from same stock, reserve 2 lanes for the wider transmitter on composite.
            rx = channels * tiles
            is_comp = mat.startswith("composite")
            tx = 2 if is_comp else 3
            # 3.5mm TX occupies 3.8mm with kerf. 3 TX + 9 RX fit 42mm.
            plates = ceil((rx + (3 if is_comp else tx)) / (0.85 * per))
            for setting, rate, base, minutes, consumables in [
                ("lean", 40, 3, 3, 60),
                ("lab", 90, 8, 8, 180),
            ]:
                hours = base + (rx + tx) * minutes / 60
                rows.append(
                    {
                        "design": name,
                        "material": mat,
                        "scenario": setting,
                        "rx_tiles": rx,
                        "tx_tiles": tx,
                        "plates": plates,
                        "price_input": price,
                        "stock_usd": price * plates,
                        "labor_hours": hours,
                        "rate": rate,
                        "consumables": consumables,
                        "one_side_usd": price * plates + hours * rate + consumables,
                    }
                )
    return rows


def comparisons():
    rows = []
    for name in "AB":
        for mat, t in [("PZT", 4.4), ("1-3", 3.3)]:
            for front in ["bare", "epoxy", "filled", "dual"]:
                for back in ["light", "resin", "heavy"]:
                    st = Stack(mat, t, front, back)
                    row = evaluate(st, name)
                    tx = st.solve(GRID, AREAS["TX"])
                    row["w_at_2x"] = min(
                        80 if name == "A" else 40,
                        tx["y"].real.mean() * min(140, 0.85 / abs(tx["y"]).max()) ** 2,
                    )
                    rows.append(row)
    return rows


if __name__ == "__main__":
    write("results/coupons.csv", coupon())
    write("results/stock.csv", cost())
    write("results/faces.csv", comparisons())
