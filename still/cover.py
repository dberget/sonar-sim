"""A 12-inch fish (about -36 dB by Love's formula) tight in cover that is as loud as the bed, +10 dB or +20 dB. Pole sway 0.2 mm."""
import json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "arrays")]
import still_link as S
if __name__ == "__main__":
    import torch.multiprocessing as mp
    W, N, t = int(sys.argv[1]), int(sys.argv[2]), time.time(); jobs = [(R, 20., .2, w, 5000 + k) for R in (10., 20.) for w in (0., .1, .2, 1.) for k in range(N)]
    with mp.get_context("spawn").Pool(W) as p: rows = S.table(p.map(S.small, jobs, chunksize=4))
    Path(__file__).with_name(f"results_cover_{S.COVER:.0f}dB.json").write_text(json.dumps(rows, indent=1)); print(f"cover +{S.COVER:.0f} dB, {len(jobs)} scenes, {time.time() - t:.0f} s")
    for r in rows:
        print(f" {r['range_m']:.0f} m, cover moving {r['weeds_mm']} mm: " + " | ".join(f"{m.replace('picture minus average picture', 'simple subtract').replace('phase subtraction, self-steadied', 'steadied phase')}: " + "/".join(f"{r[m][k]:.0f}" for k in r[m] if "4 mm" in k or "0.2 mm" in k or "drift" in k) + f" (false {r[m]['false_alarm_pct']:.0f})" for m in (S.METH[0], S.METH[1], S.METH[3])))
