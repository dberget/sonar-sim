# Better ways to use 468 pieces in a LiveScope-size shell

2026-12-20. Simulation only. Every design has 468 pieces, fits 161.7 x 77.5 x 47.8 mm with no two pieces overlapping, uses 530 to 1,100 kHz, and sends the same energy.

## Short answer

**Keep Garmin's strips and steered sending, and listen on more lines.** No new layout beat Garmin's once both had every piece on its own line.

- **Best picture, 468 lines:** every piece listens separately (`pieces/extra_steered_send_all_listen.json`). Best or tied on every test in the results table, and it tells left from right. It falls apart if the software's sound speed is 1% off.
- **Best value, 48 lines, the one to build first:** each strip cut into 4 segments (`pieces/extra_segments48.json`). Most of the gain for a tenth of the lines, but no left-right sense far out.

![Designs to scale](winners_to_scale.png)

## Results

Pairs of fish read right, on new scenes. "Plain" is the ordinary picture. "Fit" adds software that looks for the two fish that best explain the echoes. -45 dB fish; likely range (95%) in brackets.

| Design | Lines | 14 in apart, 100 ft, fit | 7 in apart, 33 ft, plain | Three fish, 33 ft, plain | Side error at 100 ft | Fish over background, 33 ft |
|---|---|---|---|---|---|---|
| **LVS34 strips in 4 segments** (extra) | 48 | **77% (68-83)** | **88% (80-92)** | **72%** | none (2.6 deg) | 56 dB |
| LVS34 strips, steered sending, all pieces listen (extra) | 468 | 96% (91-98) | 82% (75-88) | 70% | 0.26 deg | 62 dB |
| LVS34 as Garmin wires it | 12 | 42% (36-49) | 51% (44-58) | 42% | none (2.8 deg) | 56 dB |
| LVS34 strips, all separate | 468 | 90% (85-93) | 17% (11-24) | 12% | 0.25 deg | 48 dB |
| Six straight columns (extra) | 468 | 65% (58-71) | 4% (2-9) | 3% | 0.35 deg | 47 dB |
| Scatter on a bulging face | 468 | 56% (49-62) | 3% (1-8) | 1% | 0.18 deg | 33 dB |
| Zigzag strips in the X (extra) | 36 | 41% (34-48) | 47% (38-56) | 40% | 0.41 deg | 34 dB |
| Scatter, Garmin's window | 468 | 30% (24-36) | 0% (0-3) | 0% | 0.28 deg | 33 dB |
| Scatter on the broad side | 468 | 20% (15-26) | 0% (0-2) | 0% | 0.18 deg | 32 dB |

"None" means it cannot tell left from right: fish were placed up to 6 degrees aside. At 100 ft the plain picture separated no pairs for any design.

**Aim matters for flat faces.** With the fan aimed 45 degrees below level instead of 67.5, the 100 ft fit scores become: separate strips 99%, six columns 96%, scatter 88% and 86%, zigzag 63%, LVS34 as wired 29%. The two steered-sending extras were not run at that aim.

## Where the gain comes from

- **Software:** at 100 ft, the fit takes the LVS34 as wired from 0 to 42%.
- **Lines:** 12 to 48 lines adds another 35 points at 100 ft, and 37 points close in with no fit at all.
- **Layout alone:** nothing, at the LiveScope's aim. The scatter layouts won the beam math (fewer ghosts, real left-right sense) and then lost the fish test.
- **Why Garmin's picture is clean:** it aims its sending as well as its listening. One wide ping heard on 468 lines leaves 8 to 24 dB more haze under a fish at 33 ft.

## What breaks it

| Stress, 100 ft, fit | 48 lines | Steered, all listen | LVS34 as wired | Separate strips, wide ping |
|---|---|---|---|---|
| As designed | 77% | 96% | 42% | 90% |
| Water 1% faster than assumed | 53% | 4% | 28% | 1% |
| Pieces off by 0.5 dB and 5 degrees | 74% | 94% | 42% | 90% |
| A third fish nearby | 0% | 0% | 0% | 0% |

The fit assumes exactly two fish, so a third one fools every design.

## The middle ground: pitch one way, lines the other

- **Zigzag strips, 36 lines:** tells sides to about 0.4 degrees with fish pairs as good as the LVS34, but the background is 22 dB worse close in.
- **Short tilted columns across the broad side, 24 to 48 lines:** poor, 3 degrees up-down. A full strip tilted 22.5 degrees needs 63 mm of depth and that side allows 44, so strips must be shortened.

## Checks on others' work

- **Codex's fit** uses the same echo equation that made its echoes. Rerun here at -45 dB: 77% for its X and 99% for its sunflower as published; 5% and 32% with a third fish; 35% and 38% in water 1% faster (spacing stays right, position shifts). At -55 dB, untold piece errors drop them to 35% and 25%.
- **Codex's 180 x 32 mm sunflower** is 174.9 mm long and does not fit. **Its X layouts** put pieces of different strips in the same place, 2 mm apart in depth, so they cannot be built as drawn.
- **`bounds.py` and `bounds2.py` in `../../mapping` hold up.** For the tuned sunflower I get 0.72 degrees up-down, 1.4 left-right and a -24 dB ghost straight ahead, against 0.71, 1.6 and -22. Its small pieces hear 14 dB less than the LVS34's strips with separate lines.

## How sure

- **Fairly sure** that more lines beat new layouts: the gaps are far larger than the likely ranges.
- **Less sure of the size.** Both recommended designs came after the locked exam, though they were scored on new scenes with the locked rules. One mud bottom model, point-like fish, still boat, no weeds.
- **Assumed:** electronics noise, 40 dB of signal at 100 ft, 8 mm piece depth, and that the LVS34 really has about 12 lines.
- **Prior art:** steering by pitch with fixed wiring is described in Garmin's US 8,811,120.

## How it was done

Rules were locked first (`SCORING.md`, hashes in `results/scoring_lock.txt`; amendment and follow-up are dated there). 1,380 layouts in 14 families were scored by beam math, then 9 designs took echo tests: 80 practice scenes to set alarm levels, then 120 to 200 new ones per distance.

| File | What it does |
|---|---|
| `core.py`, `families.py` | pieces, shell and overlap checks, beam math, layout families |
| `search.py`, `quick.py`, `pick.py`, `hybrid.py`, `uses.py` | the search and the extras |
| `finals.py`, `grade.py` | echo tests and grading |
| `codex_stress.py`, `check_bounds.py` | checks on others' work |
| `pieces/*.json` | piece tables, mm and degrees |
| `results/finals.json`, `ranking.json`, `uses.json`, `codex_stress.json` | numbers |
