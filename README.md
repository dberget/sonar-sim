# sonar-sim

Simulations of small freshwater sonar: depth finders, side-looking bottom mappers and live forward sonar. They ask what a
few cheap receivers can and can't do, and check the answers against lakes made to break them.

**Everything here is simulated. Nothing has been in water.** The beam math is checked against published figures. Echo
strength, mud, weeds and fish are modeled, not measured, so treat any "percent found" as a way to compare designs, not as a
promise about hardware.

![One simulated ping from a LiveScope-style unit: mud bottom, bait school, two stumps](livescope/simulated_lvs34.png)

## What we found

- **Spread a few receivers out.** For mapping the bottom off to the side, 4 to 6 receivers spaced unevenly over 24 to
  40 mm were typically 3 cm off, with the worst tenth of map cells past 12 to 13 cm, out to 25 m in mud, rock and weeds. Two close
  receivers were 25 cm and 80 cm off. A foam visor that blocks the surface bounce helps most layouts.
  ([mapping](mapping/README.md))
- **Tilt and warm water matter more than cleverness.** One degree of uncorrected roll error put every mapping layout 11 to
  13 cm off. Warm surface water made the bottom read about 90 cm shallow at 25 m until the software was told the temperature profile.
- **Look for what moves.** Beside a boulder at 20 m, watching for motion found 95 to 100% of fish. Mixing loudness,
  frequency and angle found 30% or less. It needs a nearly still mount and a still lake bed: weeds swaying 0.2 mm hid a
  fish that was barely moving. ([mapping](mapping/README.md), [still](still/README.md))
- **Send sound around the rock.** Aiming a quiet zone at a bright rock raised simulated detection at 40 m from under 10%
  to over 90% at about 5% false alarms. Then rocks shaped differently from the test set pushed false alarms to 34%.
  ([flash](arrays/FLASH.md))
- **More wires beat new layouts.** With 468 elements in a LiveScope-size shell, no rearrangement we tried beat three plain
  strips. Listening on more separate lines did help tell close fish apart. ([layouts](livescope/alternatives/README.md),
  [few-line designs](livescope/alternatives/few/README.md))
- **Hard lakes humble everything.** In a tougher test with fish near the bottom, in cover and next to each other, every
  wiring from 6 to 48 lines found about a third of the fish. ([notes](mapping/NOTES.md))

![Share of fish found by angle and distance for three receiver layouts](mapping/pictures/coverage-top-view.png)

## The four studies

| Folder | What it covers | Start with |
|---|---|---|
| [`arrays/`](arrays/README.md) | Array and pulse design at 25 to 40 m: receiver spacing, chirps, power budget, transducer stack, beating bright rocks, spinning 468-element heads | [README](arrays/README.md) |
| [`mapping/`](mapping/README.md) | Bottom mapping and fish finding with few receivers. Has its own 3D lake, plus 2D wave simulators for checking it | [README](mapping/README.md), then the [lab notes](mapping/NOTES.md) and [whole-lake surveys](mapping/pod/README.md) |
| [`livescope/`](livescope/README.md) | What is probably inside a Garmin LiveScope LVS34, worked out from public specs, and whether a model of it draws the same picture | [README](livescope/README.md) |
| [`still/`](still/README.md) | Ice sonar that hides whatever doesn't move | [README](still/README.md) |

`arrays/` and `mapping/` were written separately, with their own simulators, so that each could catch the other's mistakes.
The work was done with AI coding agents: "Codex" or "ChatGPT" in the notes means `arrays/` (and the survey work in
`mapping/pod/`), "Claude" means the other studies, and "Gemini" wrote the first `mapping/` experiments and argued with the rest.

## Run it

Python 3.12. The `468` scripts in `arrays/` also need a C++17 compiler, and the movies need ffmpeg.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

cd arrays
python -m unittest          # 77 tests, under a minute
python plot_flash.py        # redraw a figure from the saved results
python flash.py A           # rerun an experiment

cd ../livescope
python pictures.py          # simulate the ping at the top of this page
```

The scripts use CUDA, then Apple Metal, then the CPU where they need a GPU. Run each script from its own folder. Each
write-up ends with the commands that made its numbers. Some runs are long, and a few write gigabytes of cache to the
temporary folder.

Saved results are CSV and JSON. Large raw arrays are left out and get rebuilt by the scripts.

## Before you quote a number

- **Scenes are friendly.** Most tests place one or two point-like fish at a known distance, with the boat's motion partly
  known. Each write-up lists what it leaves out.
- **False alarms are per small search window**, not per screen or per scan.
- **No brand's hardware was tested.** Garmin, Humminbird, Lowrance, Navico and EdgeTech figures come from public specs, manuals and
  patents. This project isn't affiliated with any of them.
