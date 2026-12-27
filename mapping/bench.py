# bench.py
import time
import matplotlib.pyplot as plt
import torch
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from scenes import build_lake_batch, measure_ctr_db
from afe import RealismAFE
from exp_sas import run_sas_experiment


def benchmark_adc_dynamic_range():
    """Tests how hard 0 dB rock clutter clips weak fish across 10/12/14/32-bit ADCs."""
    device = get_device()
    sim = AcousticFDTD2D(h=256, w=256, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 750
    coords = torch.tensor([[32.0, 119.0], [32.0, 125.0], [32.0, 131.0], [32.0, 137.0]], device=device)
    pulse = ricker_or_chirp(n_steps, sim.dt, f0=80e3, f1=160e3, pulse_dur=40e-6, device=device)
    tx_wave = pulse[None, None, :].repeat(1, 4, 1)

    c, rho, _, _, fish_mask, _ = build_lake_batch(1, 256, 256, fish_contrast_scale=0.04, device=device, seed=99)
    ctr = measure_ctr_db(sim, c, rho, fish_mask, tx_wave, coords, coords)
    print(f"\n=== ADC Dynamic Range Kill Gate (Scene CTR = +{ctr:.1f} dB) ===")

    with torch.no_grad():
        t0 = time.perf_counter()
        rx_full = sim.forward(c, rho, tx_wave, coords, coords, use_checkpoint=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_sim = (time.perf_counter() - t0) * 1e3

        c_nf = torch.where(fish_mask, c[:, :1, :1], c)
        rho_nf = torch.where(fish_mask, torch.full_like(rho, 1000.0), rho)
        rx_nf = sim.forward(c_nf, rho_nf, tx_wave, coords, coords, use_checkpoint=False)

    print(f"GPU forward ping time (256x256 x {n_steps} steps): {ms_sim:.1f} ms")
    print(f"{'ADC Bits':<10} | {'Clipped %':<10} | {'Post-ADC Fish SNR (dB)':<22}")
    print("-" * 48)

    for bits in [10, 12, 14, 32]:
        afe = RealismAFE(dt=sim.dt, adc_bits=bits, v_ref=0.05, noise_std=1.5e-5).to(device)
        torch.manual_seed(0)
        dig_full, clip_f = afe(rx_full[:, :, 180:])
        torch.manual_seed(0)
        dig_nf, _ = afe(rx_nf[:, :, 180:])

        # True fish residual surviving quantization + clipping vs noise floor
        fish_res = dig_full - dig_nf
        torch.manual_seed(1)
        dig_nf_2, _ = afe(rx_nf[:, :, 180:])
        noise_est = (dig_nf - dig_nf_2) / (2.0**0.5)

        snr_db = 10.0 * torch.log10((fish_res.pow(2).mean() + 1e-18) / (noise_est.pow(2).mean() + 1e-18)).item()
        print(f"{bits:<10} | {clip_f * 100:<10.2f} | {snr_db:+.2f} dB")


def save_sas_diagnostics(out_path: str = "sas_autofocus.png"):
    res = run_sas_experiment(seed=7, return_artifacts=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    panels = [
        ("Naive IMU SAS (Smeared)", res["naive"]),
        (f"Neural Autofocus SAS ({res['auto_err_mm']:.2f} mm RMSE)", res["autofocus"]),
        ("Oracle True-Pose SAS", res["oracle"]),
    ]
    vmax = res["oracle"].quantile(0.995).item()
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img.numpy(), cmap="inferno", vmin=0, vmax=vmax, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Cross-range (px)")
        ax.set_ylabel("Depth (px)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved diagnostic plot -> {out_path}")


if __name__ == "__main__":
    benchmark_adc_dynamic_range()
    save_sas_diagnostics()
