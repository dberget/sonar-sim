from pursuit import Head, run, write

rows = []
for s, n in [(3, 16), (2, 8), (3, 12), (3, 24)]:
    for mode in ["full", "regular", "jitter"] if n == 16 else ["full"]:
        h = Head("B", s, n, (-0.06, -0.02), mode)
        for r in run(
            h,
            range(71000, 71012),
            [(0.18, 0), (-0.18, 0.45), (0.18, -0.45)],
            768,
            gap=0.38,
            penalty=0.012,
            grid=(0, -0.5, 0.5),
        ):
            print(
                h.label,
                r["x"],
                r["speed"],
                r["both"],
                r["possible"],
                r["false"],
                r["threshold"],
            )
            rows.append(r)
            write("results/pursuit_gap.csv", rows)
