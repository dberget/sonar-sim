# Better LiveScope-size layouts on few receive lines

2026-12-20. Simulation only. 468 pieces in the LVS34's shell every time, equal watts. A receive line is one amplifier plus digitizer. Rules were locked first (`SCORING.md`).

## Short answer

- **At 12 lines, one design beats the LVS34: the same strips, each cut in 2** (`pieces/segments2_12.json`). In the plain picture at 33 ft it separates far more fish 7 inches apart. At 100 ft it is ahead only when both are held to the same false-alarm rate.
- **The LVS34 itself needs only 6 receive lines.** Pieces at 0 and 180 degrees hear exact opposites, so each pair can share one amplifier. Cost: 0.04 dB of hearing, 0.02 degrees of sharpness. Garmin's US 8,811,120 describes it.
- **Left-right on 12 lines works close in, not far out.** The LVS34's X with two columns places a fish to 0.6 degrees at 33 ft with pairs about as good as the LVS34, but has no side sense at 100 ft. All strips facing forward has it at both distances, but covers 43% of the fan and the reader finds far fewer fish.
- **Finding a single fish does not improve.** The trained reader in `mapping/zoom/designs.py` scores 95% with segments and 94% without.

![To scale](few_lines_to_scale.png)

## Results

Pairs of -45 dB fish read right on new scenes, with the likely range (95%). Near: 7 inches apart at 33 ft, ordinary picture. Far: 14 inches apart at 100 ft, with software that looks for the best pair. Lakes: the same in 13 random lakes, told where to look. Reader: single fish or pairs found at 5% false alarms, run by `mapping/zoom/designs.py`.

| Design | Receive lines | Send lines / pings | Fan covered | Loudness against LVS34 | Near pairs, plain | Far pairs, fit | Far, equal false alarms | Lakes, fit | One fish: side error, far | Two fish: both sides right, far | Reader finds fish |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LVS34 as wired (needs 6) | 6-12 | 6 / 2 | 100% | +0.0 dB | 42% (33-51) | 65% (56-73) | 54% (45-63) | 38% (30-46) | cannot tell | cannot tell | 94% |
| Strips cut in 2 | 12 | 6 / 2 | 100% | +1.0 dB | 74% (66-81) | 72% (64-80) | 72% (64-80) | 53% (45-61) | cannot tell | cannot tell | 95% |
| Strips cut in 4, lines switched | 12 | 6 / 4 | 100% | -1.0 dB | 80% (72-86) | 87% (79-92) | 87% (79-92) | 57% (48-65) | cannot tell | cannot tell | not run |
| All strips forward, 2 columns | 12 | 12 / 2 | 43% | +11.5 dB | 43% (35-52) | 52% (43-60) | 58% (49-67) | 19% (13-27) | 0.51 deg | 32% (24-40) | 66% |
| All strips forward, plain | 6 | 6 / 2 | 39% | +5.8 dB | 22% (15-30) | 53% (44-62) | 54% (45-63) | 52% (43-60) | 0.62 deg | 1% (0-5) | not run |
| LVS34 X, 2 columns | 12 | 10 / 2 | 97% | -0.7 dB | 44% (36-53) | 56% (47-64) | 57% (49-66) | 39% (31-48) | cannot tell | cannot tell | not run |
| Strips cut in 4 | 24 | 6 / 2 | 100% | +1.4 dB | 78% (70-85) | 84% (77-90) | 84% (77-90) | 60% (51-68) | cannot tell | cannot tell | 95% |
| Cut in 4, 2 columns, switched | 24 | 6 / 4 | 98% | +0.2 dB | 72% (63-79) | 97% (92-99) | 97% (92-99) | 86% (79-91) | cannot tell | cannot tell | not run |
| Strips cut in 5, wider pieces | 30 | 6 / 2 | 100% | +3.2 dB | 80% (72-86) | 98% (93-99) | 98% (93-99) | 91% (85-95) | cannot tell | cannot tell | not run |
| Strips cut in 6, wider pieces | 36 | 6 / 2 | 100% | +3.3 dB | 81% (73-87) | 98% (94-100) | 98% (94-100) | 93% (87-96) | cannot tell | cannot tell | not run |
| Cut in 4, 2 columns | 48 | 12 / 2 | 100% | +1.2 dB | 78% (69-84) | 92% (86-96) | 92% (86-96) | 78% (71-85) | 0.51 deg | 63% (54-71) | not run |
| Scatter ceiling | 468 | 468 / 1 | 100% | - | 0% (0-3) | 23% (17-32) | 22% (16-31) | 22% (15-29) | 0.32 deg | 70% (61-77) | not run |

"Equal false alarms" sets every design to 2% using all its scenes. The LVS34's far score swings with that setting (42% in the last exam, 54 to 65% here), so use this column to compare. The scatter ceiling leads only on left-right; aimed 45 degrees below level it reached 88% far in the last exam.

**Pair software at 33 ft** (not in the table): the LVS34 scores 99% and strips cut in 2 score 86%. The software picked the right pair in 116 of 120 scenes for the cut strips; the alarm level then rejected some. Close in, the plain picture is the better guide.

## What each step buys

| Receive lines | Best design | What it adds | What it costs |
|---|---|---|---|
| 12 | strips cut in 2 | close pairs show as two in the plain picture (42% to 74%) | 6 more lines than the LVS34 needs |
| 24 | strips cut in 4 | more far pairs (72% to 84%); little change close in | 12 more lines |
| 30 | strips cut in 5 | nearly all far pairs (98%), and 91% in the cluttered lakes | 6 more lines |
| 36 | strips cut in 6 | nothing clear over 30 | 6 more lines |
| 48 | strips cut in 4, two columns | left-right to about 0.5 degrees over the full fan | 12 sending lines; a little worse on pairs than 30 |

The 30 and 36 line designs also have 6 mm wide pieces. Tested alone, width changed nothing for pairs (strips cut in 2: 71% against 72% far; cut in 4: 82% against 84%), so the gain is from the segments. Wider pieces narrow the side view to about 16 degrees.

## Software that counts the fish itself

The old pair software assumed exactly two fish, and a third one fooled it every time at 100 ft. `count.py` adds one fish at a time, re-aims all of them, and stops when what is left is quiet enough. Nobody tells it the count or the spacing. Right means the count is right and every fish is in place, at 100 ft, about 14 inches apart, on 150 new scenes.

| Design | Receive lines | One fish | Two fish | Three fish | Three faint fish (-55 dB) | Empty water, false fish |
|---|---|---|---|---|---|---|
| LVS34 as wired | 6 | 100% (98-100) | 54% (46-62) | 14% (9-20) | 0% (0-2) | 0.7% |
| Strips cut in 2 | 12 | 100% (98-100) | 92% (87-95) | 57% (49-65) | 0% (0-2) | 0.0% |
| Strips cut in 4 | 24 | 100% (98-100) | 95% (90-97) | 83% (76-88) | 39% (31-47) | 1.3% |
| Strips cut in 5 | 30 | 100% (98-100) | 96% (92-98) | 85% (78-90) | 29% (23-37) | 0.7% |
| Cut in 4, two columns | 48 | 99% (95-100) | 93% (88-96) | 84% (77-89) | 67% (59-74) | 2.0% |

- **More lines help most here.** The LVS34 usually blurs three fish into fewer.
- **Faint fish are still hard,** because the alarm level has to sit above the bottom's glow.
- **Limits:** mud bottom only, still boat, point-like fish, 100 ft only, and the software knows the true sound speed. Not run at 33 ft or in the 13 lakes.
- **One rule was added after seeing practice scenes, before any exam score:** answers at the lowest edge of the search area are the bottom, not fish (`SCORING.md`).

## Ideas that did not work

- **Switching 12 lines between two halves from ping to ping:** 87% far if nothing moves, 49% if the fish or boat shifts a fraction of a wave between pings. For motionless fish only.
- **Three whole strips facing forward, uneven gaps, 6 lines:** one fish is placed to 0.6 degrees, but two fish at the same distance come out right 1% of the time. That is the side confusion we worried about.
- **Wider pieces on the same lines:** louder by about 1.7 dB, no better at pairs.

## How sure

- **Fairly sure at 33 ft:** the ranges for 12 lines and the LVS34 do not touch. Past 12 lines they all overlap.
- **Not sure at 100 ft for 12 lines:** by the locked score the ranges overlap. In the 13 lakes they just touch.
- **One locked test was useless:** "is the loudest spot the fish" scored 0% for every design, because the lake bottom is louder. The trained reader answers that question.
- **Assumed:** noise level, 8 mm piece depth, still boat within a ping, point-like fish.
- **Prior art:** pitch steering and the pairing trick are both described in Garmin's US 8,811,120.

## Files

| File | What it does |
|---|---|
| `flex.py` | layouts with segments, columns, paired lines, separate sending |
| `claim.py`, `search.py`, `pick.py` | the pairing check, the search (448 layouts), the finalists |
| `exam.py`, `moving.py`, `grade.py`, `report.py` | echo tests, the movement test, grading, tables |
| `count.py`, `grade_count.py` | the software that counts the fish itself |
| `pieces/*.json` | piece tables. `for_reader/` holds unpaired copies for `mapping/zoom/designs.py` |
