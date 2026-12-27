# exp_sas.py
import math
import torch
import torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from scenes import build_lake_batch


def matched_filter_analytic(rx: torch.Tensor, pulse: torch.Tensor) -> torch.Tensor:
    """
    Pulse-compresses rx (P, T) against pulse (T,) and returns complex analytic signal (P, T).
    Peak for a reflector at round-trip time tau lands strictly at sample index tau / dt.
    """
    T = rx.shape[-1]
    n_fft = 1 << (2 * T - 1).bit_length()
    RX = torch.fft.fft(rx, n=n_fft, dim=-1)
    P = torch.fft.fft(pulse, n=n_fft, dim=-1)
    MF = RX * torch.conj(P)[None, :]

    # Analytic signal multiplier (zero negative freqs, double positive freqs)
    h = torch.zeros(n_fft, device=rx.device, dtype=rx.dtype)
    h[0] = 1.0
    h[1 : n_fft // 2] = 2.0
    h[n_fft // 2] = 1.0
    z = torch.fft.ifft(MF * h[None, :], dim=-1)[..., :T]
    return z


def tdbp_image(
    z_analytic: torch.Tensor, # (P, T) complex
    y_pos: torch.Tensor, # (P,) grid coords
    x_pos: torch.Tensor, # (P,) grid coords
    gy: torch.Tensor, # (Gh, Gw)
    gx: torch.Tensor, # (Gh, Gw)
    dx: float,
    dt: float,
    c_est: float,
    coherent: bool = True,
) -> torch.Tensor:
    """Differentiable Time-Domain Back-Projection using bilinear F.grid_sample."""
    P, T = z_analytic.shape
    dist = torch.sqrt((gy[None] - y_pos[:, None, None]) ** 2 + (gx[None] - x_pos[:, None, None]) ** 2 + 1e-6)
    sample_idx = (2.0 * dist * dx / c_est) / dt
    norm_t = 2.0 * (sample_idx / (T - 1)) - 1.0
    grid = torch.stack([norm_t, torch.zeros_like(norm_t)], dim=-1) # (P, Gh, Gw, 2)

    if coherent:
        z_in = torch.stack([z_analytic.real, z_analytic.imag], dim=1)[:, :, None, :] # (P, 2, 1, T)
        samp = F.grid_sample(z_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        summed = samp.sum(dim=0) # (2, Gh, Gw)
        return torch.sqrt(summed[0] ** 2 + summed[1] ** 2 + 1e-12)
    else:
        env = z_analytic.abs()[:, None, None, :] # (P, 1, 1, T)
        samp = F.grid_sample(env, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return samp.sum(dim=0)[0]


def sharpness_loss(img: torch.Tensor) -> torch.Tensor:
    """Negative Muller-Buffington contrast (maximizes focused peak intensity vs background smear)."""
    I = img**2
    return -(I.pow(2).sum() / (I.sum().pow(2) + 1e-12)) * 1e4


def run_sas_experiment(seed: int = 7, return_artifacts: bool = False):
    device = get_device()
    P = 16 # 16 synthetic aperture pings simulated in ONE GPU batch
    H, W = 256, 256
    sim = AcousticFDTD2D(h=H, w=W, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 800

    # Shared rigid lake scene across all P pings
    c1, rho1, fish_xy, _, _, temp_c = build_lake_batch(
        batch_size=1, h=H, w=W, temp_range=(15.0, 15.0), fish_contrast_scale=0.10, device=device, seed=seed
    )
    c_est = c1[0, 30, 30].item() # Known from $1 thermistor
    c = c1.expand(P, -1, -1)
    rho = rho1.expand(P, -1, -1)

    # True trajectory: smooth sweep + boat/motor wobble (up to +/- 6 mm = +/- 3 cells)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    x_nom = torch.linspace(56.0, 200.0, P, device=device)
    y_nom = torch.full((P,), 34.0, device=device)
    wobble_y = 2.8 * torch.sin(torch.linspace(0, 3.2 * math.pi, P, device=device)) + 0.6 * torch.randn(P, device=device, generator=g)
    wobble_x = 1.2 * torch.randn(P, device=device, generator=g)
    y_true = y_nom + wobble_y
    x_true = x_nom + wobble_x

    # Noisy IMU estimate (still has ~2.5 mm residual drift -> destroys coherent SAS)
    y_imu = y_true + 1.2 * torch.randn(P, device=device, generator=g)
    x_imu = x_true + 0.8 * torch.randn(P, device=device, generator=g)

    coords_true = torch.stack([y_true, x_true], dim=-1)[:, None, :] # (P, 1, 2)
    pulse = ricker_or_chirp(n_steps, sim.dt, f0=90e3, f1=180e3, pulse_dur=35e-6, device=device)
    tx_wave = pulse[None, None, :].repeat(P, 1, 1)

    with torch.no_grad():
        rx = sim.forward(c, rho, tx_wave, coords_true, coords_true, use_checkpoint=False)[:, 0, :]
        # Mute direct transmit blast
        rx[:, :120] = 0.0
        z_mf = matched_filter_analytic(rx, pulse)

    # Imaging grid covering mid-water + boulder + bottom
    gy, gx = torch.meshgrid(
        torch.linspace(75.0, 195.0, 96, device=device),
        torch.linspace(48.0, 208.0, 128, device=device),
        indexing="ij",
    )

    with torch.no_grad():
        img_oracle = tdbp_image(z_mf, y_true, x_true, gy, gx, sim.dx, sim.dt, c_est, coherent=True)
        img_naive = tdbp_image(z_mf, y_imu, x_imu, gy, gx, sim.dx, sim.dt, c_est, coherent=True)

    # Differentiable 2-stage autofocus starting from noisy IMU
    dy = torch.zeros(P, device=device, requires_grad=True)
    dx_off = torch.zeros(P, device=device, requires_grad=True)
    opt = torch.optim.Adam([dy, dx_off], lr=0.12)

    for step in range(1, 121):
        opt.zero_grad()
        # Keep mean offset zero to prevent rigid global translation
        y_hat = y_imu + (dy - dy.mean())
        x_hat = x_imu + (dx_off - dx_off.mean())

        coherent = step > 40 # Stage 1: envelope alignment; Stage 2: carrier phase lock
        img = tdbp_image(z_mf, y_hat, x_hat, gy, gx, sim.dx, sim.dt, c_est, coherent=coherent)
        imu_prior = 0.02 * (dy.pow(2).mean() + dx_off.pow(2).mean())
        loss = sharpness_loss(img) + imu_prior
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_hat = y_imu + (dy - dy.mean())
        x_hat = x_imu + (dx_off - dx_off.mean())
        img_auto = tdbp_image(z_mf, y_hat, x_hat, gy, gx, sim.dx, sim.dt, c_est, coherent=True)

        # Measure relative pose RMSE (removing any constant global shift)
        imu_err_mm = ((y_imu - y_true - (y_imu - y_true).mean()).pow(2) + (x_imu - x_true - (x_imu - x_true).mean()).pow(2)).mean().sqrt().item() * 2.0
        auto_err_mm = ((y_hat - y_true - (y_hat - y_true).mean()).pow(2) + (x_hat - x_true - (x_hat - x_true).mean()).pow(2)).mean().sqrt().item() * 2.0
        s_naive = -sharpness_loss(img_naive).item()
        s_auto = -sharpness_loss(img_auto).item()
        s_oracle = -sharpness_loss(img_oracle).item()

    print(f"[SAS Autofocus] Pose RMSE: IMU {imu_err_mm:.2f} mm -> Autofocus {auto_err_mm:.2f} mm")
    print(f"[SAS Autofocus] Sharpness: Naive {s_naive:.2f} | Autofocus {s_auto:.2f} | Oracle {s_oracle:.2f}")

    if return_artifacts:
        return {
            "naive": img_naive.cpu(), "autofocus": img_auto.cpu(), "oracle": img_oracle.cpu(),
            "imu_err_mm": imu_err_mm, "auto_err_mm": auto_err_mm,
            "s_naive": s_naive, "s_auto": s_auto, "s_oracle": s_oracle,
        }


if __name__ == "__main__":
    run_sas_experiment()
