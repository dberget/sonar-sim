# Spinning sunflower trial

The 180 × 32 mm face is repopulated for each receiver count. A separate 156-element transmitter uses 300 W for 1.8 ms at 15 pings/s and 10 rpm. Each successive ping turns 4°. A uses 1040 kHz. B uses 980 kHz and shifts the forward fan by about 2°. The model assumes comparable conversion and noise. Hardware switching and real-time end-to-end operation remain untested.

## What counts as success

Two injected point echoes at equal range (28.5–30.8 m) differ by 35.56 cm in elevation arc, up to 1° in azimuth and 0–3 dB in strength. The solver gets three candidates in the 28–31 m block. A hit requires range within 10 cm, midpoint elevation within 0.45°, separation within 7 cm and fit score at least 3 dB. This measures estimated separation, not visual resolution or correct azimuth. A false split is any reported 20–60 cm pair on a background or single-injection trial. Background fish remain in the scene.

[Receiver counts](results/receiver_counts.csv) covers 1,100 pairs per strength in the original sweep. 256 was the smallest requested count meeting 90% at both strengths and under 5% false splits. Extra trials at 208 and 224 also passed initially. On fresh scatter with range refocusing and complementary receive weights, 208 and 224 missed weak separation and 256 had 6.11% false splits.

## Moving pairs

[Schedule results](results/alternating_summary.csv) compare single views, repeats and both alternating orders. Adjacent pings share target motion, with yaw correction and estimate-level fusion. The two schedules reuse the same trials. Each holdout scene has 400 draws per strength across ten shared heading backgrounds and 1,200 controls. Noise draws differ by view. There is no within-pulse Doppler. Results are offline paired replays.

| 256 receivers | −45 dB | −55 dB | False splits |
|---|---:|---:|---:|
| Holdout AA | 98.25% | 95% | 7.25% |
| Holdout AB | 98.5% | 95% | 3% |
| Holdout BA | 97.75% | 93.5% | 10.75% |
| Shoal AB | 1% | 0% | 0.08% |
| Shoal BA | 0.5% | 0% | 0% |

The shoal raises the bed by 1.2 exp(−((y−30)/6)²) metres with the same scatter weights, targets, calibration and noise. The fixed 10.45–13.5° clutter model misses much of the raised bed. [Range candidate counts](results/candidate_check.csv) show failure before pair fitting. Low false splits here reflect missed detections. Test adaptive bottom estimation on separate development lakes, then score frozen settings on unseen terrain, including rough rocks, vegetation, multipath and motion. Report results by terrain, heading and clearance above bottom.

## Reproduce moving holdout and shoal

Run from arrays/ with the local environment active. The summary script also expects the initial 192, 208 and 256 and holdout 208 captures. For initial captures use seed 92761 and 16 draws with no holdout argument.

```sh
export SONAR_FORWARD=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for SONAR_VIEW in A B; do
    export SONAR_VIEW
    python sunflower468.py 180x32@256 35017
    python alternating.py 256 40 holdout
    python alternating.py 256 40 shoal
done
python alternating.py 256 report holdout
python alternating.py 256 report shoal
python view_report.py
python receiver_report.py
```
