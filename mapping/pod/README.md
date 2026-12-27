# Two-sided survey pod: what a whole-lake survey would look like

These simulations take the [bottom mapping](../README.md) echo model and ask what happens when a boat carries it around a
lake: which lane spacing to drive, when to go back, how near shore the map holds up, and how few receivers will do.
Everything is synthetic. No pod has been built or tested here.

The simulated pod hangs at the transom. Each side has a 150 mm transmit strip above six receive rows spread over 40.5 mm
([the uneven layout](../cg_layouts.json)), facing 30° down, under a 20 mm acoustic visor. A separate down-looking channel
fills in under the hull.

| Study | Question | Short answer |
|---|---|---|
| [SURVEY.md](SURVEY.md) | How accurate is one side, 1 to 25 m out? | 2.5 cm typical and 10 cm at the 90th percentile with 0.1° of roll error. A 1° fixed mount error ruins it past 10 m |
| [lake/](lake/README.md) | How far apart can the lanes be? | 17 m was the widest that met the target on every run. Use 15 to 16 m |
| [lake/adaptive/](lake/adaptive/README.md) | Is a coarse grid plus targeted revisits better? | It matched a 15 m grid in 23 of 24 trials with normal echoes and 1 of 24 with weak ones |
| [lake/adaptive/shallow/](lake/adaptive/shallow/README.md) | What about the 2 and 3 ft contours by shore? | Raw soundings miss them. Two near-shore loops plus a fitted bank slope recover most of them |
| [modes/terrain/](modes/terrain/README.md) | How few receive rows? | Five per side matched six. Three was clearly worse |
| [modes/terrain/fleet/](modes/terrain/fleet/README.md) | Does one route work on every lake shape? | 6 m lanes plus a shoreline loop passed on 123 of 128 made-up lakes |

The numbered `rows*.npz`, `map*.npz` and path files that the later scripts read are not in git. Each README lists the
scripts that write them, in order. Start with `python survey.py 6`, then `lake/residuals.py`.
