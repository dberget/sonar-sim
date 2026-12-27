# exp_nulling.py
import math
import torch
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from scenes import build_lake_batch, measure_ctr_db


def main():
    device = get_device()
    print(f"Running Cognitive Null-Steering test on: {device}")

    sim = AcousticFDTD2D(h=256, w=256, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 750 # Covers full propagation to bottom and back on 256x256

    # 4-element sparse TX/RX array near top center (~lambda/2 spacing at 120 kHz -> ~6 mm -> 3 cells)
    cx = 128
    ty = 32
    coords = torch.tensor([[ty, cx - 9], [ty, cx - 3], [ty, cx + 3], [ty, cx + 9]], dtype=torch.long)

    # Single deterministic lake scene with boulder + weak fish
    c, rho, fish_xy, clutter_mask, fish_mask, temp_c = build_lake_batch(
        batch_size=1, h=256, w=256, fish_contrast_scale=0.05, device=device, seed=42
    )

    # Baseline: standard identical CHIRP on all 4 elements
    base_pulse = ricker_or_chirp(n_steps, sim.dt, f0=80e3, f1=160e3, pulse_dur=45e-6, device=device)
    tx_base = base_pulse[None, None, :].repeat(1, 4, 1)

    ctr_db = measure_ctr_db(sim, c, rho, fish_mask, tx_base, coords, coords)
    print(f"Scene baseline Clutter-to-Target Ratio: +{ctr_db:.1f} dB (water {temp_c.item():.1f} C)")

    with torch.no_grad():
        _, energy_base = sim.forward(
            c, rho, tx_base, coords, coords, use_checkpoint=False, record_energy=True
        )
        base_fish_e = energy_base[fish_mask].mean().item()
        base_clut_e = energy_base[clutter_mask].mean().item()
        base_ratio = 10 * math.log10((base_fish_e + 1e-18) / (base_clut_e + 1e-18))
        print(f"[Baseline] Fish/Clutter illumination ratio: {base_ratio:+.2f} dB")

    # Optimize arbitrary 4-channel TX waveforms (active window = first 160 samples)
    tx_active_len = 160
    tx_params = tx_base[:, :, :tx_active_len].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([tx_params], lr=2e-2)

    for step in range(1, 41):
        opt.zero_grad()
        # Normalize total TX power so the optimizer can't cheat by turning up volume
        tx_norm = tx_params / (tx_params.pow(2).mean().sqrt() + 1e-8) * tx_base[:, :, :tx_active_len].pow(2).mean().sqrt()
        tx_full = torch.cat([tx_norm, torch.zeros((1, 4, n_steps - tx_active_len), device=device)], dim=-1)

        _, energy = sim.forward(
            c, rho, tx_full, coords, coords, chunk_size=50, use_checkpoint=True, record_energy=True
        )

        fish_e = energy[fish_mask].mean()
        clut_e = energy[clutter_mask].mean()
        # Maximize log(fish_energy / clutter_energy) + mild smoothness penalty for real DAC bandwidth
        smooth_pen = (tx_norm[:, :, 1:] - tx_norm[:, :, :-1]).pow(2).mean()
        loss = torch.log(clut_e + 1e-12) - torch.log(fish_e + 1e-12) + 0.05 * smooth_pen
        loss.backward()
        opt.step()

        if step % 10 == 0:
            ratio = 10 * math.log10((fish_e.item() + 1e-18) / (clut_e.item() + 1e-18))
            gain = ratio - base_ratio
            print(f"Step {step:02d} | Fish/Clutter: {ratio:+.2f} dB (Net Gain: {gain:+.2f} dB)")


if __name__ == "__main__":
    main()
