from pursuit import Head, run, write

rows = []
cases = [
    (0.18, 0.0),
    (-0.18, 0.0),
    (0.18, 0.45),
    (-0.18, 0.45),
    (0.18, -0.45),
    (-0.18, -0.45),
    (-0.26, 0.28),
    (0.30, -0.72),
    (0.0, 0.0),
]
for name, s, n, mode in [
    ("B", 2, 8, "full"),
    ("B", 3, 12, "full"),
    ("B", 3, 16, "full"),
    ("A", 2, 12, "full"),
    ("B", 3, 12, "regular"),
    ("B", 3, 12, "jitter"),
    ("B", 3, 8, "full"),
]:
    h = Head(name, s, n, (-0.06, -0.02), mode)
    for r in run(
        h,
        range(75000, 75016),
        cases,
        1024,
        h == Head("B", 3, 12, (-0.06, -0.02)),
        gap=0.38,
        penalty=0.012,
        grid=(0, -0.5, 0.5),
    ):
        rows.append(r)
        write("results/pursuit_confirm.csv", rows)
        print(h.label, r["decoder"], r["x"], r["speed"], r["both"], r["false"])
