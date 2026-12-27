# exp_sas_mti.py
import math
import torch
import torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from exp_sas import matched_filter_analytic, sharpness_loss
from realism import HardRealismAFE, build_hard_lake_batch


def tdbp_complex(z_analytic, y_pos, x_pos, gy, gx, dx, dt, c_est) -> torch.Tensor:
    """Returns complex coherent TDBP image (2, Gh, Gw) [real, imag] for coherent change detection."""
    P, T = z_analytic.shape
    dist = torch.sqrt((gy[None] - y_pos[:, None, None]) ** 2 + (gx[None] - x_pos[:, None, None]) ** 2 + 1e-6)
    sample_idx = (2.0 * dist * dx / c_est) / dt
    norm_t = 2.0 * (sample_idx / (T - 1)) - 1.0
    grid = torch.stack([norm_t, torch.zeros_like(norm_t)], dim=-1)
    z_in = torch.stack([z_analytic.real, z_analytic.imag], dim=1)[:, :, None, :]
    samp = F.grid_sample(z_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return samp.sum(dim=0) / math.sqrt(P)


def run_moving_sas_mti(seed: int = 21):
    device = get_device()
    P = 16
    H, W = 256, 256
    sim = AcousticFDTD2D(h=H, w=W, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    afe = HardRealismAFE(dt=sim.dt, adc_bits=14, blank_steps=260, f_center=60e3, pwm_rfi_prob=0.20, gain_jitter_db=0.5).to(device)
    n_steps = 2600

    # Static background (thermocline + hard bottom + proud boulder, NO static fish)
    bg = build_hard_lake_batch(
        1, H, W, temp_range=(16.0, 16.0), n_fish_range=(0, 0), thermocline=True, bubbles=False, device=device, seed=seed
    )
    c_est = bg["c"][0, 40, 128].item() # Surface thermistor estimate (intentionally unaware of thermocline drop!)
    c_seq = bg["c"].repeat(P, 1, 1)
    rho_seq = bg["rho"].repeat(P, 1, 1)

    # Inject a swimming fish moving ~0.8 mm/ping horizontally (drifts ~12.8 mm across the 16-ping sweep)
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    fish_y0, fish_x0 = 128.0, 118.0
    vx_px_per_ping = 0.45
    vy_px_per_ping = -0.15
    for p in range(P):
        fy = fish_y0 + p * vy_px_per_ping
        fx = fish_x0 + p * vx_px_per_ping
        fm = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 2.4**2
        c_seq[p] = torch.where(fm, c_seq[p] * 0.90, c_seq[p])
        rho_seq[p] = torch.where(fm, torch.tensor(900.0, device=device), rho_seq[p])

    # Bobbing trolling-motor sweep (2 overlapping passes of 8 pings emulate fast back-and-forth or DPCA track)
    g = torch.Generator(device=device).manual_seed(seed + 3)
    x_pass = torch.linspace(64.0, 192.0, P // 2, device=device)
    x_nom = torch.cat([x_pass, x_pass], dim=0)
    y_true = 34.0 + 2.5 * torch.sin(torch.linspace(0, 3.5 * math.pi, P, device=device)) + 0.5 * torch.randn(P, device=device, generator=g)
    x_true = x_nom + 1.0 * torch.randn(P, device=device, generator=g)

    y_imu = y_true + 1.2 * torch.randn(P, device=device, generator=g)
    x_imu = x_true + 0.8 * torch.randn(P, device=device, generator=g)

    coords = torch.stack([y_true, x_true], dim=-1)[:, None, :]
    pulse = ricker_or_chirp(n_steps, sim.dt, f0=45e3, f1=75e3, pulse_dur=55e-6, device=device)
    tx_wave = pulse[None, None, :].repeat(P, 1, 1)

    with torch.no_grad():
        rx_raw = sim.forward(c_seq, rho_seq, tx_wave, coords, coords, use_checkpoint=False)
        rx_dig, _ = afe(rx_raw, apply_jitter=True)
        z_mf = matched_filter_analytic(rx_dig[:, 0, :], pulse)

    gy, gx = torch.meshgrid(
        torch.linspace(80.0, 196.0, 96, device=device),
        torch.linspace(56.0, 200.0, 120, device=device),
        indexing="ij",
    )

    # Two-stage autofocus on rigid background
    dy = torch.zeros(P, device=device, requires_grad=True)
    dx_off = torch.zeros(P, device=device, requires_grad=True)
    opt = torch.optim.Adam([dy, dx_off], lr=0.10)

    for step in range(1, 121):
        opt.zero_grad()
        y_hat = y_imu + (dy - dy.mean())
        x_hat = x_imu + (dx_off - dx_off.mean())
        if step <= 40:
            env_img = tdbp_complex(z_mf.abs().to(torch.complex64), y_hat, x_hat, gy, gx, sim.dx, sim.dt, c_est)[0]
            loss = sharpness_loss(env_img)
        else:
            zc = tdbp_complex(z_mf, y_hat, x_hat, gy, gx, sim.dx, sim.dt, c_est)
            loss = sharpness_loss(torch.sqrt(zc[0] ** 2 + zc[1] ** 2 + 1e-12))
        loss = loss + 0.02 * (dy.pow(2).mean() + dx_off.pow(2).mean())
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_hat = y_imu + (dy - dy.mean())
        x_hat = x_imu + (dx_off - dx_off.mean())

        # Full coherent static+dynamic map vs. Coherent Two-Pass MTI residual
        z_pass1 = tdbp_complex(z_mf[: P // 2], y_hat[: P // 2], x_hat[: P // 2], gy, gx, sim.dx, sim.dt, c_est)
        z_pass2 = tdbp_complex(z_mf[P // 2 :], y_hat[P // 2 :], x_hat[P // 2 :], gy, gx, sim.dx, sim.dt, c_est)

        img_static = torch.sqrt((z_pass1[0] + z_pass2[0]) ** 2 + (z_pass1[1] + z_pass2[1]) ** 2 + 1e-12)
        img_mti = torch.sqrt((z_pass1[0] - z_pass2[0]) ** 2 + (z_pass1[1] - z_pass2[1]) ** 2 + 1e-12)

        # Measure Fish-to-Boulder Peak Contrast (dB) before vs after MTI cancellation
        fish_win = ((gy - (fish_y0 + 7 * vy_px_per_ping)) ** 2 + (gx - (fish_x0 + 7 * vx_px_per_ping)) ** 2) <= 10.0**2
        boulder_roi = F.interpolate(bg["boulder_mask"].float()[None], size=gy.shape, mode="nearest")[0, 0].bool()

        c_static_db = 20.0 * math.log10((img_static[fish_win].max().item() + 1e-12) / (img_static[boulder_roi].max().item() + 1e-12))
        c_mti_db = 20.0 * math.log10((img_mti[fish_win].max().item() + 1e-12) / (img_mti[boulder_roi].max().item() + 1e-12))

        pose_err_mm = (
            (y_hat - y_true - (y_hat - y_true).mean()).pow(2)
            + (x_hat - x_true - (x_hat - x_true).mean()).pow(2)
        ).mean().sqrt().item() * 2.0

    print(f"[SAS+MTI Thermocline] Pose RMSE: {pose_err_mm:.2f} mm")
    print(f"[SAS+MTI Contrast] Static SAS: {c_static_db:+.1f} dB -> MTI Residual: {c_mti_db:+.1f} dB (Gain: {c_mti_db - c_static_db:+.1f} dB)")
    return {"pose_err_mm": pose_err_mm, "mti_gain_db": c_mti_db - c_static_db}


if __name__ == "__main__":
    import statistics as st
    R = [run_moving_sas_mti(s) for s in range(21, 37)]
    print("MEDIAN pose err mm", round(st.median(r["pose_err_mm"] for r in R), 2), "| MTI gain dB", round(st.median(r["mti_gain_db"] for r in R), 2), "| scenes where it helped", sum(r["mti_gain_db"] > 0 for r in R), "/", len(R))
