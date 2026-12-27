# Driving a synthetic lake survey

[Illustrated atlas](routes.pdf) · [All route summaries](summary.csv) · [By shape](families.csv) · [Fastest successful routes in retrospect](winners.csv) · [Held-out choices](choices.csv)

## Objective

Minimize (active metres + transit metres) / 1.5 m/s + 8 seconds per transition between survey legs. Require at least 95% recovery and at least 95% precision. Recovery is the fraction of true one-foot contour points with a chart point at the same level within 1 m. Precision reverses the comparison. Measure every 25 cm along lines after identical 1.5 m display smoothing. Missing contours fail. The winner is the best among 50 tested routes, not a mathematical optimum over all possible paths.

The first 32 routes covered 116 of 128 lakes with at least one qualifying plan. Adding 18 denser choices raised that to 124. The four unresolved cases were shallow lakes. Over all 128, 6 m lengthwise lanes plus an edge circuit met both targets on 123, with median duration 57.2 minutes. A 12 m grid with the same edge strategy met them on 115 with a 35.0 minute median. A lengthwise 15 m grid alone passed 85. The short direction often won on narrow lakes, where reaching both banks offsets extra turns.

A simple two-fold check chose one setting per lake family on eight training lakes, maximizing the number passing both tests and breaking ties by median time. It applied that setting to the other eight, then swapped halves. This reached both targets on 112 of 128 lakes with a 27.7 minute median. It assumes the family is known. It is a policy comparison within this simulation, not an independent validation of the generator or a guarantee for new lakes.

## Assumptions

- 128 generated beds, 16 per shape, 0.61–5.86 ha, one noise realization per lake and route. Grid axes refer to the generator's lengthwise and crosswise directions. A plus sign adds shoreline circuits. Rings use successive insets from the surveyable boundary. Crosshatches combine both grid directions.
- Boat paths use the largest connected region of the known bed at least 1.2 m deep and 3 m from land. The edge circuit is roughly 3 m inside that boundary. All water, including unsurveyable margins, counts toward scores. Start and return at the westernmost accessible coarse node. Transit uses a straight segment where possible or an approximate route around obstacles on a 1 m graph. Turns carry a fixed time penalty. No turning-radius, acceleration, wake, currents or hazard avoidance model. Maps show active tracks only.
- The five-row strip library comes from six previous 30 m acoustic simulations. A range correction is fit on alternating halves. Both sides use resampled strips, a geometric visibility check, 25 m maximum reach, 2° minimum angle, 30 cm cutoff and a separate down estimate. The screening model assumes residual roll uncertainty of 0.10°, 15 cm horizontal and 2 cm vertical error per leg. It does not refit roll per route. It reuses the strip errors outside the original 4 m test regime. Curves use the nearest track sample and approximate shadow tests. No waveforms were simulated for every lake.
- Contours include estimated bank slopes within 4 m of shore and soundings, with an ideal shoreline. Many beds also depend on shoreline distance, favoring that fit. The direct depth metric counts all missing cells as misses and excludes these estimates. This exercise compares survey strategies, not real navigation accuracy.

Run bench.py 128, dense.py, results.py, policy.py and atlas.py in order with python. The two raw tables are runs.csv and dense.csv. The area field is square metres.
