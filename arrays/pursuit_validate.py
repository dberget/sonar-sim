from pursuit import Head, run, write

cases = [
    (0.18, 0),
    (-0.18, 0),
    (0.18, 0.45),
    (-0.18, 0.45),
    (0.18, -0.45),
    (-0.18, -0.45),
    (0.30, 0.45),
    (0.0, 0),
]
rows = []
for h in [
    Head("B", 3, 24),
    Head("B", 2, 8),
    Head("B", 3, 16),
    Head("A", 2, 24),
    Head("B", 3, 24, (-0.06, 0.06)),
]:
    for row in run(
        h, range(70000, 70016), cases, 1024, h in (Head("B", 3, 24), Head("B", 2, 8))
    ):
        rows.append(row)
        write("results/pursuit_validate.csv", rows)
        print(
            h.label, row["decoder"], row["x"], row["speed"], row["both"], row["false"]
        )
