from pursuit import Head, run, write

rows = []
for n, s in [(8, 2), (12, 4), (16, 3), (20, 3), (24, 3), (20, 4)]:
    for mode in ["full", "regular", "jitter"] if n in (12, 20) else ["full"]:
        h = Head("B", s, n, (0.0, 0.0), mode)
        rows.extend(
            run(h, range(66100, 66106), [(0.18, 0), (-0.18, 0.45), (0.18, -0.45)], 384)
        )
        print(
            h.label,
            [
                (
                    round(float(r["both"]), 1),
                    round(float(r["false"]), 1),
                    round(float(r["threshold"]), 1),
                )
                for r in rows[-3:]
            ],
        )
        write("results/pursuit_sizes.csv", rows)
