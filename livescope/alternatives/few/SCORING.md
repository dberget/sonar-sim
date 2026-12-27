# Few-line designs: rules, locked 2026-12-20 before any run

Everything in ../SCORING.md still holds (shell, 468 pieces, no overlaps, equal watts, the search score, the pair tests, 2% false pairs, 95% ranges). Added:

1. **Receive lines are a hard limit.** A line is one amplifier plus digitizer. Tiers: up to 16, up to 24, up to 32, up to 48. Nothing above 64. Sending lines and pings per picture are counted separately. Two pieces joined with opposite polarity into one amplifier count as one line. Switching lines between groups from ping to ping is allowed; each group then gets only its share of the energy.
2. **Search:** best locked score in each tier, for (a) the LVS34's three tilts and (b) all three strips facing the same way. Winner of a tier = best score that keeps at least 95% of the 135 degree fan. Narrower fans are reported beside it, not as winners.
3. **Echo tests on scenes never used before:** practice 18000 and up, exam 19000 and up.
   - the same pair tests, far and near
   - side, one fish: how far off left or right (middle error), and how often it is wrong by more than 3 degrees
   - side, two fish at the same distance and depth, 4 to 10 degrees apart sideways: how often both are placed within 2 degrees, loudest first, then again after taking the first one out. One guess each, no hints
   - all side fish lie within 6 degrees of straight ahead; -45 and -55 dB
4. **13 random lakes** (../../../mapping/zoom/lakes13.py) at 29.5 m: pairs 14 inches apart, shown as two in the plain picture, and by the pair-finding software; and how often the loudest spot 2 to 10 degrees below level is the fish, at 5% false alarms from lakes with no fish.
5. **Trained reader:** run by the team lead on the same piece tables.
6. Always beside: LVS34 as wired, and the 468-line scatter as the ceiling.
7. If nothing at 16 lines or fewer beats the LVS34 outside the 95% ranges, the report says so in those words.

Clarification, added before any exam scene was run: in the 13 lakes the two-fish question is asked only within 1.2 degrees of where the fish are, for every design, because the bottom lies just below them. "Loudest spot" stays unaided, as in rule 4.

Added after the exam: 24 to 30 lines changed two things at once, more segments and wider pieces (6 mm instead of 4.7). To separate them, the LVS34, strips cut in 2 and strips cut in 4 are repeated with 6 mm pieces, same scenes and rules. Reported as extras.

## Adding fish one at a time, locked 2026-12-20 before any run
The software is never told how many fish there are, or the spacing. It adds the fish that best explains what is left, re-aims all the fish it has, and repeats, up to 5. It stops when the loudest leftover is below an alarm level: the larger of a fixed level and a share of the loudest fish. Both are chosen on practice scenes (28000 to 28079): among settings where empty water gives a fish in at most 2% of scenes and a single fish becomes two or more in at most 5%, the one that gets most 2 and 3 fish scenes right. One setting per design and distance.
Exam: scenes 29000 to 29149, with 0, 1, 2 and 3 fish, -45 and -55 dB. "Right" = the count is right and every fish is within 0.35 of the tested spacing up-down. Also reported: share of fish found, and false fish per scene. Designs: the LVS34, strips cut in 2, 4 and 5, and the 48-line design with sides.

Amendment, made from practice scenes only, before any exam score of this test was looked at: in empty water every loud answer sat at the lowest edge of the search area (11.2 degrees below level at 100 ft), where the real bottom is in the shallowest lakes. Answers within 0.5 degrees of that edge are called bottom, not fish, for every design. They are still subtracted, and they do not count toward the loudest fish. No true fish lies there.
