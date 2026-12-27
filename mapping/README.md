# Side-looking bottom mapping: simulations of 2026-12-19

Can a cheap boat sonar map the lake bottom out to the side, instead of one depth line under the hull? Everything here
is simulation. Nothing has been in water.

[`../arrays`](../arrays/README.md) is a separate study of the same question, with its own `lake3d.py`. The two have
separate simulators, so they check each other. The receiver spacings marked "ChatGPT" here come from that study's `arrays.json`
and `aperture.py` (`cg_layouts.json`).

[NOTES.md](NOTES.md) is the running log of what came next: finding fish from a drifting boat, receiver searches, and
LiveScope-class hardware. [pod/](pod/README.md) uses this simulator to plan whole-lake surveys.

## Where it ended up

The layout that held up best: **4 to 6 receivers spread unevenly over 24 to 40 mm, a foam visor of about 20 mm above them, and
temperature readings at several depths.**

Typical / worst-10% depth error in cm, 4 m of water, out to 25 m on one side, 0.5 m map cells.

| Layout | Glassy water, flawed receivers | Weak mud, loud rocks, weeds, visor | Same, no visor |
|---|---|---|---|
| Navico patent example, 2 receivers | 45 / 146 | 25 / 80 | 179 / 248 |
| 6 at about half a wavelength | 7 / 38 | 6 / 29 | 6 / 41 |
| EdgeTech 6205s2 manual, 10 receivers | 3 / 13 | 3 / 16 | 3 / 16 |
| **6 spread over 40 mm** | **2 / 10** | **3 / 12** | **4 / 18** |
| 4 spread over 24 mm | 3 / 12 | 3 / 13 | 6 / 21 |
| Depth line under the boat only | 21 / 70 | 11 / 45 | 11 / 45 |

The first column is `results/results_consumer.json`, except the 4-receiver row, which is from `results/results_final.json`
(receivers hanging straight down rather than tilted 30 degrees, same lakes). The others are `results/results_mud.json` and
`results/results_mud2.json`. Columns use different lakes, so compare down, not across.

No consumer product was tested. Makers do not publish their receiver layouts. The Navico rows are examples from patents
and the EdgeTech row is the layout in its manual (section 3.1.1). All of them run through our own processing.

- **Surface bounce** decides the layout. It ruins 2 receivers. Wide spacing or a visor fixes it.
- **Warm surface water bends the sound.** With the top 1.5 m up to 4 C warmer, the bottom reads about 90 cm shallow at
  25 m. Six thermometers with 0.2 C error bring that to about 5 cm (`thermo_gpu.py`, one scene, flat bottom).
- **Roll matters.** With a roll sensor off by 1 degree, every layout tried in `stress.py` is 11 to 13 cm off, about 20 cm in the far half.
- **Stitching pings as the boat moves** works in calm motion (40 of 40 scenes) and fails in rough motion (10 of 40).
  It was no sharper than averaging the same pings with adaptive processing (`decide.py`).
- **Dropped:** cancelling rocks with custom pings, fish depth from surface bounces, a silicone or steel lens, a small
  brass cavity (on physics grounds, never run in full), live 3D from 4 static channels.

## Later the same day: software tricks and finding fish

Same rules: simulation only. Fish scores are "found at the right spot, with false alarms on 5% of fish-free scenes".

| Question | Answer | Script |
|---|---|---|
| Can wide frequency sweeps replace receivers? | Partly. 2 receivers at 270 + 630 + 750 kHz: 3 / 12 cm, 2.4% big misses with a visor, against 3 / 10 cm, 1.0% for our 6 | `mad.py`, `onewire.py` |
| Does breeding 1,400 layouts beat our plan? | No. Better typical error, same or more big misses on unseen lakes | `evolve.py` |
| Can one channel do it (pitch-steered bar)? | Not reliably. 4 / 23 cm and 6% big misses with a visor, 11% in weeds. Useless without the visor | `onewire.py` |
| The water surface as a free antenna? | Real (fails when the reflection is switched off) but misses about 20% past 15 m and dies in waves | `mad.py`, `evolve.py` |
| Quiet zone aimed at a boulder (from `../arrays/FLASH.md`)? | On a rough boulder it beat plain pings only for the tall unit at 20 m: 45% against 15% | `quiet.py` |
| Split channels along the boat, or stack them tall? | Tall. Splitting did worse at 10 m, and nothing worked past 20 m with the unit held still | `focus.py` |
| Mix loudness, frequency and angle between pings? | Did not help. Looking for what MOVED did: 95 to 100% at 20 m against 30% or less | `hdr.py` |
| Can mud echoes replace a motion sensor? | In 12 of 12 scenes a hand-wobbled path came back to 0.05 mm or better | `dip.py`, `shake.py` |
| Lower the unit while pinging? | One 40 m scene: fish went from 0.1 to about 9 times the strongest false spot. Full test not finished | `dip.py` |

| Which layout survives rough treatment (`gauntlet.py`, 10,277 designs, 256 unseen lakes)? | Height, not clever spacing. With sloppier parts and the tilt sensor 0.5 degrees off, our 40 mm plan went from a penalty of 25 to 107. Units 140 to 300 mm tall with as few as 3 to 6 receivers at 90 to 210 kHz stayed near 25. Evenly spaced twins did about as well | `gauntlet.py` |
| Do tiny repeating path errors fake a fish (`ghosts2.py`)? | Not up to 0.04 mm: fish still stood out in 21 of 24 scenes. At 0.1 mm, 19 of 24. Keeping only what three bands agree on gave 22 to 23 of 24 up to 0.04 mm | `ghosts2.py` |

Cautions on these:

- The simple alarm rule in `quiet.py`, `focus.py` and `hdr.py` uses one brightness level for every scene. Overloading the recorder raised scores in `hdr.py`, which points at the rule, not the idea. Treat those scores as low and compare only within a table.
- "Looking for what moved" assumes 0.3 mm of shake and a perfectly still lake bed. Ice or a solid dock, not a boat.
- A path error that repeats, even 0.02 to 0.05 mm, makes sharp ghost copies of a boulder right where fish hang (raised by Gemini; the math checks). `ghosts2.py` found it matters above about 0.04 mm, and comparing bands helps.
- `focus.py` shows 0% for "left or right of it" at 10 and 20 m because almost no fish were placed there. Ignore that column.
- `boat.py` (units in odd places on the boat) was stopped before it gave results. `weird.py` has practice scores only, no final exam.
- `hdr.py` first ran with lake noise 35 dB too low, set from mud in the boulder's shadow. That run was thrown away.
- `gauntlet.py` does not model how loud mud is at each frequency, and one transducer may not cover 90 to 210 kHz and 450 kHz. Its winners were chosen on 64 practice lakes.
- `band.py` reads how fast the flat bottom fattens on real LiveScope screen recordings. Brightness on screen is not true loudness, so it gives an upper limit on blur, not a beam width.
- Water temperature layers are missing from everything in this section.

Training data and models: `fish3d.py` builds fish from a body, air bladder, spine and skull. A 30 cm fish is -34.6 dB side-on (published: -35.3 and -36.9), grows with length at a slope of 22.6 (published: 22.9 to 30), and is 21.5 dB quieter end-on (published: 17.4 to 19.6). `votes_data.py` and `menu_data.py` make the lakes. `votes.py`, `listen.py`, `crew.py` and `choose.py` are the models. Rock types, weeds, sloppy hardware and traps in the exam are never trained on.

## What not to trust

- `lake3d.py`, `stress.py`, `hard.py`, `cross.py`, `final.py`, `consumer.py` and `mud.py` have **straight-line sound**.
  Bending is only in `thermo_gpu.py`.
- **Medians hide misses.** Cells are medians of many readings. Per reading, 6 close receivers missed by more than 20 cm
  in 16% of cases under glassy water. Only `mud.py` counts big misses.
- Most runs use 24 pings per 30 m, so `covered_pct` near 35 is the ping spacing, not a failure.
- Echo strength is set relative to the scene, not computed from watts. Real mud at a shallow angle may be too weak at
  25 m. `mud.py` tries 20, 10 and 3 dB on mud at 15 m.
- `hard.py` ties the bottom texture to the place, but pings from one spot still share only a small part of it, so
  averaging over pings is somewhat generous.
- The full-wave 2D check (`mpes.py`) is less kind than the 3D lake: with a calm surface and 6 close receivers, 6.5% of
  depth on structure against 16.8% for guessing flat, but 4.5% against 3.4% over all cells.
- `thermo_gpu.py` subtracts the grid's own error, measured in even water. That error reaches 70 cm past 22 m.

## Files

| Files | What they are |
|---|---|
| `engine.py`, `elastic.py` | 2D wave simulators, fluid and solid. `fuzz.py` checks them against rules physics must obey |
| `lake3d.py` | Full-size 3D lake at 450 kHz, from point scatterers |
| `stress.py` | Receiver mismatch, crosstalk, poor roll sensor |
| `hard.py`, `cross.py`, `final.py` | Mirror-like surface with flawed receivers, over several layouts |
| `consumer.py`, `hard2.py` | Published layouts beside ours, all tilted 30 degrees down |
| `mud.py`, `mud2.py` | Weak mud, loud rocks, dense weeds, noise, a real visor |
| `thermo_gpu.py` | Sound bending in warm water, and the thermometer fix |
| `swath.py`, `mpes.py` | Bottom mapping in the 2D wave simulator |
| `decide.py`, `track_*.py`, `race.py`, `combo.py` | Stitching pings and tracking the boat's bob from the echoes |
| `mad.py`, `evolve.py`, `weird.py`, `gauntlet.py`, `onewire.py`, `boat.py` | Searches over frequencies, receivers and mounting, on shared lakes |
| `hdr.py`, `quiet.py`, `focus.py`, `shake.py`, `dip.py` | Finding a fish beside a boulder: ping mixes, quiet zones, layouts, motion, lowering the unit |
| `fish3d.py`, `votes_data.py`, `menu_data.py` | Realistic fish and the training lakes |
| `votes.py`, `listen.py`, `crew.py`, `choose.py` | Small models: voting, raw echoes, choosing pings, choosing sensors |
| `scene_pic.py`, `hdr_pics.py`, `pictures/` | Pictures of simulated scenes |
| `focusbar.py`, `ghosts.py` | Self-focusing side-scan bar |
| `fixed.py`, `*_long.py` | Gemini's first tests with pings long enough to reach the targets, and baselines |
| `exp_*.py`, `bench.py`, `scoreboard.py`, `scenes.py`, `realism.py`, `afe.py`, `models.py`, `dpca_closure_tracker.py` | Gemini's code. Its own runs stop before most echoes return, and its 80-180 kHz band is too fine for a 2 mm grid. `engine.py` merges its two versions; an off-by-one in the tracker is fixed |

## Running

Run from this folder with Python 3.12, `torch`, and `matplotlib` for Gemini's plots. Scripts write `results_*.json`
where they run. The archived ones are in `results/`.

```sh
python lake3d.py            # 5 missions, 8 lakes each, about 20 min on an M3 Pro
python final.py 10 8        # processes, lakes
python consumer.py 10 8
python mud.py 8 6
python mud2.py
python thermo_gpu.py        # GPU, about 6 min
python stress.py crosstalk  # any word from a case name runs just that case
```

`race.py` and `combo.py` need `rough_dev.pt`, which `track_rough.py` writes.
