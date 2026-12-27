# Spinning sunflower image replay

The manual gain viewer (`results/gain.html`, written by `gain_view.py`, not in git) contains the first draw per environment for all five injection cases. The PDF gallery (`sonar_gallery.py`, not in git) and PNG use automatic levels and alternating pings. The slider instead uses fixed per-stage power references from development data. Values are simulated display offsets, unrelated to any commercial gain scale.

## Protocol

Use the [lake generator](LAKE_TESTS.md) and unchanged 256-channel acquisition with one preceding ping at 15 Hz, 10 rpm, 300 W peak and 1.8 ms. A previous 1040 kHz ping gives AA. The alternate 980 kHz ping also changes the phase fan, so AB is a combined change. In each comparison the current ping is identical. We rotate the background by 4° and translate the injected points together at up to 0.65 m/s radial, 0.3 m/s vertical and 0.4 m/s transverse speed. Other scatterers remain static. Each sequence spans two pings, without within-pulse Doppler. No real-time benchmark or hardware test.

Development used seeds starting at 91000. Final evaluation starts at 96000 with five backgrounds per type and six draws per background. Cases within a draw share noise and geometry. Each type has 30 pairs per strength and 90 control cases. These are exploratory point estimates on correlated trials. Water absorption and electronics are unchanged across environments.

## Image formation

The overview is the existing tapered beam. The adaptive image is maximum power across every third azimuth in the whitened dictionary. RL uses five Richardson–Lucy iterations with an approximate 0.24° Gaussian response. Temporal and frequency modes geometrically average power after a single translation estimated from matching cues. Sparse restoration estimates two angular components and amplitudes from complex data, with 0.107° Gaussian display kernels and residual image context. It does not know true spacing. Confidence tests the pulse envelope and elevation bounds. Combined modes use deconvolution, fusion and confidence. Gated variants smooth unsupported texture, use compatible prior fits and can restore a previous pair at a supported current cue. This can produce convincing false structure. Raw beams and reconstructed images must be interpreted separately.

## Scoring and gain

Search the full 28–31 m by 2–9.5° crop for two local maxima within two range pixels, separated by 20–60 cm and a valley of at least 3 dB. Both peaks must be within 12 dB of the top of the scale. Hits require range within 10 cm, each vertical position within 10 cm, and spacing within 7 cm of 35.56 cm. Any visible pair in a control is a nuisance including possible actual background bait. The earlier single-column profile test is not directly comparable. Automatic top is the greater of peak and 125 times median power. Manual gain changes fixed clipping and visibility limits in 2 dB increments from −12 through +18 dB. The viewer allows 1 dB steps. The color scale spans 28 dB. Scores use pre-render powers and clipped contrast, not human ratings.

[Method summary](results/visible_summary.csv) · [Manual gain sweep](results/manual_gain.csv) · [Development](results/visible_dev.csv)

## Reproduce

Use the sonar virtual environment with SciPy and Matplotlib. Intermediate matrices live in a temporary cache. Clear or version the cache after changing the generator.

```sh
export SONAR_FORWARD=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
SONAR_VIEW=A python sonar_frames.py now
SONAR_VIEW=A python sonar_frames.py A
SONAR_VIEW=B python sonar_frames.py B
for i in 0 1 2 3; do
    python sonar_images.py "$i" 4
    python sonar_gain.py "$i"
done
python visible_report.py
python sonar_gain.py
python sonar_gallery.py
python gain_view.py
python -m unittest
```
