# Ice sonar that hides whatever does not move (2026-12-19)

Simulation only. Uses `link.py`, `chirp.py`, `lake3d.py` and `aperture.py` from `../arrays` and `../mapping/engine.py` unchanged; adds pings over time, pole sway, moving cover, a fish.
Percent = fish is the strongest spot above the (known) bottom and within 20-25 cm, at about 2% false alarms. 455 kHz, 12 rows over 120 mm, 20 W.

**12-inch fish (-36 dB by Love's formula) in cover 10 dB louder than the bed, 20 m** (`cover.py`): moving 4 mm / almost frozen (0.2 mm) / drifting 2 cm/s

| Cover moves | Averaged normal picture | Still scene removed, self-steadied |
|---|---|---|
| 0 | 13 / 40 / 8 | 100 / 100 / 100 |
| 0.1 mm | 20 / 42 / 10 | 100 / 70 / 100 |
| 0.2 mm | 50 / 58 / 27 | 100 / 8 / 98 |
| 1 mm | 95 / 100 / 80 | 100 / 3 / 88 |

- In cover no louder than the bed the normal picture already finds that fish 100% at 10 and 20 m. No gain there.
- Tiny targets (-55 dB, about 1 inch) survive 0.1 mm of weed motion and are gone by 0.2 mm (`weeds.py`). 200 kHz did not loosen that limit (same 120 mm array; off the model's calibration).
- Sway: steadying on the scene handles 1 mm in `still_link.py`. Full wave (`still_wave.py`, 6 scenes): fish strongest in 5-6 of 6 up to 0.2 mm sway, 1 of 6 at 1 mm, 0 of 6 with weeds moving 0.2 mm. Normal picture 0 of 6. A ghost shows behind the fish (its moving shadow).
- A fish frozen for 5 s (`pause.py`, -45 dB): lost in waving weeds with a 1.5 s background (12-22%), kept with 30 s (99-100%).
- Waving weeds trigger a fixed threshold constantly (100%). Learning each direction's normal flicker cuts that to 0-3%, still finding the -45 dB fish 80-100% of the time, but not -55 dB.

Not modelled: current that changes over minutes, ice reverberation in the link model, jig and line, several fish. Cover loudness is assumed, not measured.
Not finished: cover +20 dB, and the freezing fish at 200 kHz (both stopped).
