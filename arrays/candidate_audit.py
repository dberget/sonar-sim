"""Oracle coverage of the peak list, independent of ranking and thresholds."""

import csv

from adaptive import SPAN
from adaptive_score import labels
from rough_fit import read, splits

if __name__ == "__main__":
    assert SPAN == 320
    with open("results/candidate_coverage.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(["design", "n", "either", "narrow", "wide"])
        for name in "AB":
            x, _, truth = read(name, splits[-1])
            match = labels(x, truth)[1::2]
            out.writerow(
                [
                    name,
                    len(match),
                    *(m.any(1).sum() for m in (match, match[:, :4], match[:, 4:])),
                ]
            )
