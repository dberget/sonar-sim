"""How still must the weeds be? Same scenes as still_link.py, 10 m, pole sway 0.2 mm, finer steps of weed motion.
FREQ=200000 moves the model off its 455 kHz calibration (transducer numbers are then guesses)."""
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "arrays")]
import lake3d

FREQ = float(os.environ.get("FREQ", 455000))
lake3d.F = FREQ
lake3d.K = 2 * math.pi * FREQ / lake3d.C
import still_link as S

S.BW = 150000 if FREQ > 3e5 else 60000

if __name__ == "__main__":
    import torch.multiprocessing as mp

    workers, n = int(sys.argv[1]), int(sys.argv[2])
    t = time.time()
    jobs = [(10.0, 20.0, 0.2, w, 5000 + k) for w in (0.0, 0.03, 0.05, 0.1, 0.2, 0.5) for k in range(n)]
    with mp.get_context("spawn").Pool(workers) as p:
        res = p.map(S.small, jobs, chunksize=4)
    rows = S.table(res)
    (HERE / f"results_weeds_{FREQ / 1e3:.0f}k.json").write_text(json.dumps(rows, indent=1))
    print(f"{FREQ / 1e3:.0f} kHz, {len(jobs)} scenes, {time.time() - t:.0f} s")
    for r in rows:
        print(f"weeds {r['weeds_mm']} mm:")
        for m in S.METH:
            print(f"   {m:34s}", {k: v for k, v in r[m].items() if "drift" not in k})
