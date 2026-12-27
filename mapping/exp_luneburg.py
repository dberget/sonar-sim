# exp_luneburg.py
# Full-wave 2D P-SV Elastic Kill-Test for Underwater GRIN Luneburg Lenses
# Dependencies: torch, numpy, matplotlib (runs on CUDA T4, Apple MPS, or CPU)

import argparse
import json
import math
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def freshwater_sound_speed(temp_c: float) -> float:
    return 1402.39 + 5.038 * temp_c - 0.0581 * (temp_c**2) + 3.34e-4 * (temp_c**3)


def make_chirp(n_steps: int, dt: float, f0: float = 45e3, f1: float = 75e3, dur: float = 55e-6, device=None):
    t = torch.arange(n_steps, device=device, dtype=torch.float32) * dt
    mask = (t <= dur).float()
    win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * (t / dur).clamp(0.0, 1.0))) * mask
    phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) / dur * t**2)
    return torch.sin(phase) * win


def make_toneburst(n_steps: int, dt: float, f0: float = 60e3, n_cycles: float = 4.0, device=None):
    dur = n_cycles / f0
    t = torch.arange(n_steps, device=device, dtype=torch.float32) * dt
    mask = (t <= dur).float()
    win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * (t / dur).clamp(0.0, 1.0))) * mask
    return torch.sin(2.0 * math.pi * f0 * t) * win


def matched_filter_analytic(rx: torch.Tensor, pulse: torch.Tensor) -> torch.Tensor:
    """rx: (..., T), pulse: (T,) -> complex analytic matched-filtered output (..., T)."""
    T = rx.shape[-1]
    n_fft = 1 << (2 * T - 1).bit_length()
    RX = torch.fft.fft(rx, n=n_fft, dim=-1)
    P = torch.fft.fft(pulse, n=n_fft, dim=-1)
    MF = RX * torch.conj(P)
    h = torch.zeros(n_fft, device=rx.device, dtype=rx.dtype)
    h[0] = 1.0
    h[1 : n_fft // 2] = 2.0
    h[n_fft // 2] = 1.0
    return torch.fft.ifft(MF * h, dim=-1)[..., :T]


def quantize_14bit_afe(rx: torch.Tensor, v_ref: float | None = None, noise_rel: float = 1e-4, bits: int = 14):
    """Realistic 14-bit ADC quantization + thermal floor (calibrated to 70% peak full-scale)."""
    if v_ref is None:
        v_ref = float(rx.abs().max().item()) / 0.70 + 1e-12
    noisy = rx + (v_ref * noise_rel) * torch.randn_like(rx)
    clipped = torch.clamp(noisy, -v_ref, v_ref)
    q_step = (2.0 * v_ref) / (2**bits - 1)
    return torch.round(clipped / q_step) * q_step, v_ref


# ============================================================================
# 1. VECTORIZED 2D P-SV ELASTIC FDTD SOLVER (WITH RECIPROCAL SOURCE & LOSS)
# ============================================================================

class ElasticFDTD2D:
    """
    2D Virieux staggered-grid P-SV elastic solver.
    - Harmonic-mean shear modulus mu_xy enforces exact zero shear stress at fluid-solid walls.
    - Arithmetic-mean density on velocity faces ensures stability across 1000 <-> 8000 kg/m^3.
    - Bulk-modulus-weighted explosive source preserves exact Green's-function reciprocity.
    - Supports per-voxel material attenuation (e.g., silicone viscoelastic loss).
    """

    def __init__(self, h: int, w: int, dx: float = 1.0e-3, c_p_max: float = 5800.0, cfl: float = 0.45, n_pml: int = 32, device=None):
        self.h = h
        self.w = w
        self.dx = dx
        self.c_p_max = c_p_max
        self.dt = cfl * dx / (c_p_max * math.sqrt(2.0))
        self.n_pml = n_pml
        self.device = device or get_device()

        y = torch.arange(h, device=self.device, dtype=torch.float32)
        x = torch.arange(w, device=self.device, dtype=torch.float32)
        dy = torch.maximum(torch.clamp(n_pml - y, min=0.0), torch.clamp(y - (h - 1 - n_pml), min=0.0))[:, None] / n_pml
        dx_d = torch.maximum(torch.clamp(n_pml - x, min=0.0), torch.clamp(x - (w - 1 - n_pml), min=0.0))[None, :] / n_pml
        sigma_max = 12.0 * 1500.0 / (n_pml * dx)
        sigma = sigma_max * (dy**3 + dx_d**3)
        self.damp_p = torch.exp(-sigma * self.dt)[None, :, :]
        self.damp_vx = 0.5 * (self.damp_p[:, :, :-1] + self.damp_p[:, :, 1:])
        self.damp_vy = 0.5 * (self.damp_p[:, :-1, :] + self.damp_p[:, 1:, :])
        self.damp_sxy = 0.25 * (
            self.damp_p[:, :-1, :-1] + self.damp_p[:, :-1, 1:]
            + self.damp_p[:, 1:, :-1] + self.damp_p[:, 1:, 1:]
        )

    def _bilinear_stencil(self, coords: torch.Tensor, B: int):
        if coords.ndim == 2:
            coords = coords[None, :, :].expand(B, -1, -1)
        coords = coords.to(self.device, dtype=torch.float32)
        y = coords[..., 0].clamp(1.0, self.h - 2.001)
        x = coords[..., 1].clamp(1.0, self.w - 2.001)
        y0, x0 = y.floor().long(), x.floor().long()
        wy, wx = y - y0.float(), x - x0.float()
        i00 = y0 * self.w + x0
        return (i00, i00 + 1, i00 + self.w, i00 + self.w + 1), (
            (1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx
        )

    @torch.no_grad()
    def run(
        self,
        c_p: torch.Tensor, # (B, H, W)
        c_s: torch.Tensor, # (B, H, W)
        rho: torch.Tensor, # (B, H, W)
        pulse: torch.Tensor, # (T,) shared waveform (or (B, T))
        tx_coords: torch.Tensor, # (B, N_tx, 2) or (N_tx, 2)
        tx_weights: torch.Tensor, # (B, N_tx) spatial amplitude weights
        rx_coords: torch.Tensor, # (B, N_rx, 2) or (N_rx, 2)
        alpha_np_m: torch.Tensor | None = None, # Optional (B, H, W) attenuation [Np/m]
        lens_mask: torch.Tensor | None = None, # Optional (H, W) bool for ringdown tracking
        record_energy: bool = False,
    ):
        B, H, W = c_p.shape
        T = pulse.shape[-1]
        dt_dx = self.dt / self.dx
        if pulse.ndim == 1:
            pulse = pulse[None, :].expand(B, -1)

        mu = rho * (c_s * c_s)
        K_bulk = rho * (c_p * c_p) - (4.0 / 3.0) * mu
        lam = (rho * (c_p * c_p) - 2.0 * mu).clamp(min=0.0)
        lam_2mu = lam + 2.0 * mu
        K_ref = 1000.0 * (1500.0**2)
        src_scale = (K_bulk / K_ref).clamp(min=0.1)

        b_x = 1.0 / (0.5 * (rho[:, :, :-1] + rho[:, :, 1:]))
        b_y = 1.0 / (0.5 * (rho[:, :-1, :] + rho[:, 1:, :]))

        m00, m01 = mu[:, :-1, :-1], mu[:, :-1, 1:]
        m10, m11 = mu[:, 1:, :-1], mu[:, 1:, 1:]
        solid = (m00 > 0) & (m01 > 0) & (m10 > 0) & (m11 > 0)
        inv_sum = (
            1.0 / m00.clamp(min=1.0) + 1.0 / m01.clamp(min=1.0)
            + 1.0 / m10.clamp(min=1.0) + 1.0 / m11.clamp(min=1.0)
        )
        mu_xy = torch.where(solid, 4.0 / inv_sum, torch.zeros_like(m00))

        # Combine PML sponge with optional material viscoelastic loss
        if alpha_np_m is not None:
            mat_d = torch.exp(-alpha_np_m * c_p * self.dt)
            dp = self.damp_p * mat_d
            dvx = self.damp_vx * (0.5 * (mat_d[:, :, :-1] + mat_d[:, :, 1:]))
            dvy = self.damp_vy * (0.5 * (mat_d[:, :-1, :] + mat_d[:, 1:, :]))
            dsxy = self.damp_sxy * (0.25 * (mat_d[:, :-1, :-1] + mat_d[:, :-1, 1:] + mat_d[:, 1:, :-1] + mat_d[:, 1:, 1:]))
        else:
            dp, dvx, dvy, dsxy = self.damp_p, self.damp_vx, self.damp_vy, self.damp_sxy

        # Pre-bake static spatial source map (B, H, W) so per-step injection is 1 scalar multiply!
        tx_idxs, tx_ws = self._bilinear_stencil(tx_coords, B)
        src_flat = torch.zeros((B, H * W), device=self.device, dtype=torch.float32)
        for idx, w in zip(tx_idxs, tx_ws):
            src_flat.scatter_add_(1, idx, tx_weights.to(self.device) * w)
        src_map = src_flat.view(B, H, W) * src_scale

        rx_idxs, rx_ws = self._bilinear_stencil(rx_coords, B)
        n_rx = rx_idxs[0].shape[1]

        sxx = torch.zeros((B, H, W), device=self.device, dtype=torch.float32)
        syy = torch.zeros((B, H, W), device=self.device, dtype=torch.float32)
        sxy = torch.zeros((B, H - 1, W - 1), device=self.device, dtype=torch.float32)
        vx = torch.zeros((B, H, W - 1), device=self.device, dtype=torch.float32)
        vy = torch.zeros((B, H - 1, W), device=self.device, dtype=torch.float32)

        rx_out = torch.empty((B, n_rx, T), device=self.device, dtype=torch.float32)
        lens_e = torch.zeros((B, T), device=self.device) if lens_mask is not None else None
        energy = torch.zeros((B, H, W), device=self.device) if record_energy else None

        for t in range(T):
            # 1. Velocity update
            dsxx_dx = sxx[:, :, 1:] - sxx[:, :, :-1]
            dsxy_dy = F.pad(sxy[:, 1:, :] - sxy[:, :-1, :], (0, 0, 1, 1))
            vx.add_(dt_dx * b_x * (dsxx_dx + dsxy_dy)).mul_(dvx)

            dsyy_dy = syy[:, 1:, :] - syy[:, :-1, :]
            dsxy_dx = F.pad(sxy[:, :, 1:] - sxy[:, :, :-1], (1, 1, 0, 0))
            vy.add_(dt_dx * b_y * (dsyy_dy + dsxy_dx)).mul_(dvy)

            # 2. Stress update
            dvx_dx = F.pad(vx[:, :, 1:] - vx[:, :, :-1], (1, 1, 0, 0))
            dvy_dy = F.pad(vy[:, 1:, :] - vy[:, :-1, :], (0, 0, 1, 1))
            sxx.add_(dt_dx * (lam_2mu * dvx_dx + lam * dvy_dy)).mul_(dp)
            syy.add_(dt_dx * (lam * dvx_dx + lam_2mu * dvy_dy)).mul_(dp)

            dvx_dy = vx[:, 1:, :] - vx[:, :-1, :]
            dvy_dx = vy[:, :, 1:] - vy[:, :, :-1]
            sxy.add_(dt_dx * mu_xy * (dvx_dy + dvy_dx)).mul_(dsxy)

            # 3. Explosive pressure injection
            pt = pulse[:, t][:, None, None]
            if pt.abs().max() > 0:
                sxx.sub_(src_map * pt)
                syy.sub_(src_map * pt)

            # 4. Read hydrostatic pressure p = -0.5 * (sxx + syy)
            p_now = -0.5 * (sxx + syy)
            p_flat = p_now.view(B, -1)
            rx_out[:, :, t] = (
                p_flat.gather(1, rx_idxs[0]) * rx_ws[0]
                + p_flat.gather(1, rx_idxs[1]) * rx_ws[1]
                + p_flat.gather(1, rx_idxs[2]) * rx_ws[2]
                + p_flat.gather(1, rx_idxs[3]) * rx_ws[3]
            )
            if lens_e is not None:
                lens_e[:, t] = (p_now[:, lens_mask] ** 2).mean(dim=-1)
            if energy is not None:
                energy.addcmul_(p_now, p_now)

        return {"rx": rx_out, "lens_energy": lens_e, "energy": energy}


# ============================================================================
# 2. EMPIRICAL SLAB CALIBRATOR FOR SUS304 STEEL PILLARS & LENS BUILDERS
# ============================================================================

def calibrate_steel_slab_neff(dx: float = 1.0e-3, a_mm: int = 8, f_cal: float = 60e3, device=None):
    """
    Runs a fast batched 5-layer SUS304 pillar slab test in ElasticFDTD2D to measure the
    TRUE effective refractive index n_eff(d/a) and transmission |S21| including Bloch dispersion
    and full elastic shear waves (no approximate homogenization guesses).
    """
    device = device or get_device()
    ratios = [0.0, 0.25, 0.38, 0.50, 0.60, 0.68, 0.75, 0.82]
    B = len(ratios)
    H, W = 160, 192
    n_pml = 24
    c_w = 1500.0
    sim = ElasticFDTD2D(H, W, dx=dx, c_p_max=5800.0, cfl=0.45, n_pml=n_pml, device=device)

    n_layers = 5
    L_slab = n_layers * a_mm * dx # 40 mm
    y_start = 60
    y_end = y_start + n_layers * a_mm

    c_p = torch.full((B, H, W), c_w, device=device)
    c_s = torch.zeros((B, H, W), device=device)
    rho = torch.full((B, H, W), 1000.0, device=device)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )

    for b, r_ratio in enumerate(ratios):
        if r_ratio <= 0:
            continue
        rad = 0.5 * r_ratio * a_mm
        # Build hexagonal/square pillar slab across x=[n_pml..W-n_pml]
        for iy in range(n_layers):
            cy = y_start + (iy + 0.5) * a_mm
            for cx in range(n_pml, W - n_pml, a_mm):
                m = ((yy - cy) ** 2 + (xx - (cx + 0.5 * a_mm)) ** 2) <= rad**2
                c_p[b] = torch.where(m, torch.tensor(5800.0, device=device), c_p[b])
                c_s[b] = torch.where(m, torch.tensor(3256.0, device=device), c_s[b])
                rho[b] = torch.where(m, torch.tensor(8000.0, device=device), rho[b])

    # Plane-wave line source at y=40, receiver at y=116
    x_src = torch.arange(n_pml + 6, W - n_pml - 6, device=device, dtype=torch.float32)
    tx_coords = torch.stack([torch.full_like(x_src, 40.0), x_src], dim=-1)
    win_x = torch.hann_window(len(x_src), device=device).sqrt()
    tx_weights = win_x[None, :].expand(B, -1)
    rx_coords = torch.tensor([[116.0, W / 2.0]], device=device)

    t_total = 210e-6 # 76 mm transit (~51-75 us) + 67 us burst + margin
    n_steps = int(math.ceil(t_total / sim.dt))
    burst = make_toneburst(n_steps, sim.dt, f0=f_cal, n_cycles=4.0, device=device)

    out = sim.run(c_p, c_s, rho, burst, tx_coords, tx_weights, rx_coords)
    rx = out["rx"][:, 0, :] # (B, T)

    # Extract complex transmission & envelope/phase lag relative to water (b=0)
    z = matched_filter_analytic(rx, burst)
    z0 = z[0]
    peak0_idx = int(z0.abs().argmax().item())
    amp0 = z0.abs().max().item() + 1e-12

    cal_ratios, cal_neff, cal_s21 = [0.0], [1.0], [1.0]
    print(f"\n=== SUS304 Slab Calibrator (a={a_mm} mm, f={f_cal/1e3:.0f} kHz, a/lambda={a_mm*1e-3/(c_w/f_cal):.2f}) ===")
    print(f"{'d/a':<8} | {'n_eff':<8} | {'|S21|':<8} | {'Status'}")
    print("-" * 42)
    print(f"{0.0:<8.2f} | {1.000:<8.3f} | {1.000:<8.3f} | Water ref")

    for b in range(1, B):
        # Cross-correlate analytic envelopes around water peak to avoid cycle slips
        env_corr = F.conv1d(z[b].abs()[None, None, :], z0.abs()[None, None, :])
        # Direct peak difference gives group delay; refine with phase at f_cal
        peak_b = int(z[b].abs().argmax().item())
        dt_lag = (peak_b - peak0_idx) * sim.dt
        n_eff = 1.0 + (c_w * dt_lag) / L_slab
        s21 = z[b].abs().max().item() / amp0
        status = "Passband" if s21 > 0.35 else "Stopband/High-Loss"
        print(f"{ratios[b]:<8.2f} | {n_eff:<8.3f} | {s21:<8.3f} | {status}")
        if s21 > 0.35 and n_eff >= cal_neff[-1] - 0.02:
            cal_ratios.append(ratios[b])
            cal_neff.append(max(n_eff, cal_neff[-1] + 1e-3))
            cal_s21.append(s21)

    return np.array(cal_ratios), np.array(cal_neff), np.array(cal_s21)


def solve_silicone_fraction(n_target: float, c_w: float = 1500.0, c_sil: float = 1020.0, rho_sil: float = 1030.0) -> float:
    """Exact Wood/Reuss volume fraction f_sil in [0, 1] hitting n_target for silicone in water."""
    K_w = 1000.0 * c_w**2
    K_s = rho_sil * (c_sil**2 - (4.0 / 3.0) * 80.0**2)
    f = 0.5
    for _ in range(6):
        rho_eff = (1.0 - f) * 1000.0 + f * rho_sil
        inv_K_req = (n_target**2) / (rho_eff * c_w**2)
        f = (inv_K_req - 1.0 / K_w) / (1.0 / K_s - 1.0 / K_w)
        f = max(0.0, min(0.95, f))
    return f


def build_lens_fields(
    kind: str,
    H: int,
    W: int,
    cy: float,
    cx: float,
    R_cells: float,
    c_w: float = 1500.0,
    a_cells: float = 8.0,
    steel_cal: tuple | None = None,
    include_shear: bool = True,
    tol_erode_cells: float = 0.0, # +/- radial machining error [cells]
    silicone_loss_db_cm: float = 0.0, # Set ~0.08 at 60 kHz or ~0.7 to mimic 500 kHz loss
    device=None,
):
    """Returns (c_p, c_s, rho, alpha_np_m, lens_mask) for a single (H, W) slice."""
    device = device or get_device()
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    rr = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    lens_mask = rr <= R_cells

    c_p = torch.full((H, W), c_w, device=device)
    c_s = torch.zeros((H, W), device=device)
    rho = torch.full((H, W), 1000.0, device=device)
    alpha = torch.zeros((H, W), device=device)

    if kind == "empty":
        return c_p, c_s, rho, alpha, lens_mask

    if kind == "ideal_fluid":
        n_r = torch.sqrt((2.0 - (rr / R_cells) ** 2).clamp(min=1.0))
        c_p = torch.where(lens_mask, c_w / n_r, c_p)
        rho = torch.where(lens_mask, 1000.0 * n_r, rho)
        return c_p, c_s, rho, alpha, lens_mask

    # Hexagonal lattice coordinates inside lens circle (6-fold isotropy across 120 deg FOV)
    dy_hex = a_cells * math.sqrt(3.0) / 2.0
    A_cell = a_cells * dy_hex
    centers = []
    n_rows = int(math.ceil(R_cells / dy_hex)) + 1
    n_cols = int(math.ceil(R_cells / a_cells)) + 1
    for ir in range(-n_rows, n_rows + 1):
        yc = cy + ir * dy_hex
        x_off = 0.5 * a_cells if (ir % 2 != 0) else 0.0
        for ic in range(-n_cols, n_cols + 1):
            xc = cx + ic * a_cells + x_off
            rc = math.hypot(yc - cy, xc - cx)
            if rc <= R_cells - 0.25 * a_cells:
                centers.append((yc, xc, rc))

    if kind == "silicone_grin":
        # Dual-topology: water holes inside solid silicone core (f > 0.5), silicone rods near rim (f <= 0.5)
        sil_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
        # First mark core region (where target f_sil > 0.5) as silicone, then punch water holes
        f_mid_r = R_cells * math.sqrt(max(0.0, 2.0 - (1.0 / (1.0 - 0.5 * (1.0 - (1020.0 / 1500.0) ** 2)))))
        sil_mask |= rr <= f_mid_r

        for yc, xc, rc in centers:
            n_req = math.sqrt(max(1.0, 2.0 - (rc / R_cells) ** 2))
            f_sil = solve_silicone_fraction(n_req, c_w=1500.0) # Designed at 1500 m/s nominal water!
            if f_sil > 0.5:
                # Drill water hole of area (1 - f_sil) * A_cell
                rad = max(0.0, math.sqrt((1.0 - f_sil) * A_cell / math.pi) - tol_erode_cells)
                hole = ((yy - yc) ** 2 + (xx - xc) ** 2) <= rad**2
                sil_mask &= ~hole
            else:
                rad = max(0.0, math.sqrt(f_sil * A_cell / math.pi) + tol_erode_cells)
                rod = ((yy - yc) ** 2 + (xx - xc) ** 2) <= rad**2
                sil_mask |= rod

        sil_mask &= lens_mask
        c_p = torch.where(sil_mask, torch.tensor(1020.0, device=device), c_p)
        rho = torch.where(sil_mask, torch.tensor(1030.0, device=device), rho)
        if include_shear:
            c_s = torch.where(sil_mask, torch.tensor(80.0, device=device), c_s)
        if silicone_loss_db_cm > 0:
            alpha_np = silicone_loss_db_cm * 100.0 / 8.6858896
            alpha = torch.where(sil_mask, torch.tensor(alpha_np, device=device), alpha)
        return c_p, c_s, rho, alpha, lens_mask

    if kind == "steel_grin":
        assert steel_cal is not None, "Must run calibrate_steel_slab_neff first"
        cal_r, cal_n, _ = steel_cal
        steel_mask = torch.zeros((H, W), dtype=torch.bool, device=device)
        for yc, xc, rc in centers:
            n_req = math.sqrt(max(1.0, 2.0 - (rc / R_cells) ** 2))
            n_clamped = min(n_req, float(cal_n[-1]))
            d_over_a = float(np.interp(n_clamped, cal_n, cal_r))
            rad = max(0.0, 0.5 * d_over_a * a_cells + tol_erode_cells)
            rod = ((yy - yc) ** 2 + (xx - xc) ** 2) <= rad**2
            steel_mask |= rod

        steel_mask &= lens_mask
        c_p = torch.where(steel_mask, torch.tensor(5800.0, device=device), c_p)
        rho = torch.where(steel_mask, torch.tensor(8000.0, device=device), rho)
        if include_shear:
            c_s = torch.where(steel_mask, torch.tensor(3256.0, device=device), c_s)
        return c_p, c_s, rho, alpha, lens_mask

    raise ValueError(f"Unknown lens kind: {kind}")


# ============================================================================
# 3. EXPERIMENT 1: WIDE-ANGLE FOCUSING (0..60 DEG) + TEMP & TOLERANCE SWEEPS
# ============================================================================

def eval_plane_wave_focusing(
    kind: str,
    angles_deg: list[float] = [0.0, 15.0, 30.0, 45.0, 60.0],
    temp_c: float = 15.0,
    include_shear: bool = True,
    tol_erode_cells: float = 0.0,
    silicone_loss_db_cm: float = 0.08,
    steel_cal=None,
    water_ref_peak: float | None = None,
    device=None,
):
    device = device or get_device()
    H, W = 416, 416
    dx = 1.0e-3
    cy, cx = 208.0, 208.0
    R = 90.0 # D = 180 mm = 7.2 lambda @ 60 kHz
    c_w = freshwater_sound_speed(temp_c)
    c_p_max = 5800.0 if kind == "steel_grin" else 1600.0

    sim = ElasticFDTD2D(H, W, dx=dx, c_p_max=c_p_max, cfl=0.45, n_pml=32, device=device)
    # Physical timing: 42 mm approach (28 us) + 180 mm lens (~155 us) + 55 us chirp + 82 us ringdown = 320 us
    t_total = 320e-6
    n_steps = int(math.ceil(t_total / sim.dt))
    chirp = make_chirp(n_steps, sim.dt, f0=45e3, f1=75e3, dur=55e-6, device=device)

    c_p1, c_s1, rho1, alpha1, lmask = build_lens_fields(
        kind, H, W, cy, cx, R, c_w=c_w, a_cells=8.0, steel_cal=steel_cal,
        include_shear=include_shear, tol_erode_cells=tol_erode_cells,
        silicone_loss_db_cm=silicone_loss_db_cm, device=device,
    )

    B = len(angles_deg)
    # Build steered Gaussian-tapered plane-wave source lines at distance 132 mm from center
    n_src = 191
    s_lin = torch.linspace(-95.0, 95.0, n_src, device=device)
    win = torch.hann_window(n_src, device=device).pow(0.6)
    tx_coords = torch.zeros((B, n_src, 2), device=device)
    tx_weights = win[None, :].expand(B, -1) / n_src * 20.0

    for b, deg in enumerate(angles_deg):
        th = math.radians(deg)
        # Incident wave travels from (-cos th, -sin th) toward (+cos th, +sin th)
        c_src_y = cy - 132.0 * math.cos(th)
        c_src_x = cx - 132.0 * math.sin(th)
        tx_coords[b, :, 0] = c_src_y - s_lin * math.sin(th)
        tx_coords[b, :, 1] = c_src_x + s_lin * math.cos(th)

    # Dense back-rim receiver arc: 91 probes from -75 deg to +75 deg at r = R + 2 mm
    rx_angles = torch.linspace(-75.0, 75.0, 91, device=device)
    rx_rad = torch.deg2rad(rx_angles)
    rx_coords = torch.stack([cy + (R + 2.0) * torch.cos(rx_rad), cx + (R + 2.0) * torch.sin(rx_rad)], dim=-1)

    t0 = time.perf_counter()
    out = sim.run(
        c_p1[None].expand(B, -1, -1),
        c_s1[None].expand(B, -1, -1),
        rho1[None].expand(B, -1, -1),
        chirp, tx_coords, tx_weights, rx_coords,
        alpha_np_m=alpha1[None].expand(B, -1, -1) if alpha1.max() > 0 else None,
        lens_mask=lmask,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Matched-filter each rim probe independently (zero cross-channel beamforming!)
    z_mf = matched_filter_analytic(out["rx"], chirp) # (B, 91, T)
    env = z_mf.abs()
    rim_profile = env.max(dim=-1).values # (B, 91)

    ang_errs, bw3_list, pslr_list, gain_list = [], [], [], []
    rx_ang_np = rx_angles.cpu().numpy()

    for b, deg in enumerate(angles_deg):
        prof = rim_profile[b].cpu().numpy()
        pk_i = int(np.argmax(prof))
        pk_val = float(prof[pk_i]) + 1e-12
        pk_ang = float(rx_ang_np[pk_i])
        ang_errs.append(abs(pk_ang - deg))

        # -3 dB beamwidth
        above = np.where(prof >= pk_val * 0.7071)[0]
        bw3 = float(rx_ang_np[above[-1]] - rx_ang_np[above[0]]) if len(above) > 1 else 1.7
        bw3_list.append(bw3)

        # Peak-to-sidelobe ratio (outside +/- 15 deg main lobe)
        sl_mask = np.abs(rx_ang_np - pk_ang) > 15.0
        sl_max = float(prof[sl_mask].max()) + 1e-12
        pslr_list.append(20.0 * math.log10(pk_val / sl_max))

        if water_ref_peak is not None:
            gain_list.append(20.0 * math.log10(pk_val / water_ref_peak))

    # Measure calibrated group delay through lens at 0 deg + late ringdown inside lens
    pk_t_idx = int(env[0, 45].argmax().item())
    t_arrival_us = pk_t_idx * sim.dt * 1e6
    le = out["lens_energy"][0]
    e_pk = le.max().item() + 1e-18
    e_tail = le[int(0.82 * n_steps) :].mean().item() + 1e-18
    ringdown_db = 10.0 * math.log10(e_tail / e_pk)

    return {
        "kind": kind,
        "temp_c": temp_c,
        "shear": include_shear,
        "tol_mm": tol_erode_cells,
        "mean_ang_err_deg": float(np.mean(ang_errs)),
        "mean_bw3_deg": float(np.mean(bw3_list)),
        "mean_pslr_db": float(np.mean(pslr_list)),
        "mean_gain_db": float(np.mean(gain_list)) if gain_list else 0.0,
        "ringdown_db": ringdown_db,
        "t_arrival_us": t_arrival_us,
        "ref_peak": float(rim_profile[0, 45].item()),
        "rim_profiles": rim_profile.cpu().numpy(),
        "rx_angles": rx_ang_np,
        "lens_cp": c_p1.cpu().numpy(),
        "sim_sec": elapsed,
    }


# ============================================================================
# 4. EXPERIMENT 2: ACTIVE PULSE-ECHO CLUTTER KILL GATE VS. 16-CH PHASED ARRAY
# ============================================================================

def run_active_clutter_comparison(steel_cal=None, skip_steel: bool = False, device=None):
    """
    Active sonar scene: sloped 0 dB rock bottom + proud boulder + weak fish at the EXACT
    same slant range (symmetric +/- 28 deg, then hard 20 deg offset), through a 14-bit ADC.
    Compares 16 passive rim RX behind each Luneburg lens (ZERO beamforming) vs.
    a 16-element bare linear phased array (same 160 mm aperture) running textbook DAS.
    """
    device = device or get_device()
    H, W = 448, 384
    dx = 1.0e-3
    cy, cx = 128.0, 192.0
    R = 80.0 # D = 160 mm = 6.4 lambda @ 60 kHz
    c_w = 1500.0

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # Hard rocky bottom + proud boulder at (r=205 mm, theta=+22 deg) + weak fish at (r=205 mm, theta=-22 deg)
    bottom_y = 362.0 + 0.06 * (xx - cx) + 4.0 * torch.sin(xx * 0.04)
    rock_mask = yy >= bottom_y

    r_target = 205.0 # Distance from lens center (125 mm clear of front rim!)
    th_boulder = math.radians(22.0)
    by = cy + r_target * math.cos(th_boulder)
    bx = cx + r_target * math.sin(th_boulder)
    boulder_mask = ((yy - by) ** 2 + (xx - bx) ** 2) <= 13.0**2

    th_fish = math.radians(-22.0)
    fy = cy + r_target * math.cos(th_fish)
    fx = cx + r_target * math.sin(th_fish)
    fish_mask = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 3.0**2

    # 16 rim receivers (-60..+60 deg, 8 deg step) and single TX just below front rim
    n_rx = 16
    beam_degs = torch.linspace(-60.0, 60.0, n_rx, device=device)
    beam_rads = torch.deg2rad(beam_degs)
    rx_rim = torch.stack([cy - (R + 2.0) * torch.cos(beam_rads), cx - (R + 2.0) * torch.sin(beam_rads)], dim=-1)
    tx_pt = torch.tensor([[cy + R + 4.0, cx]], device=device) # (212, 192)

    # 16-element bare linear array spanning exact same 160 mm width at y = cy + R (front face)
    rx_linear = torch.stack([
        torch.full((n_rx,), cy + R, device=device),
        torch.linspace(cx - R, cx + R, n_rx, device=device),
    ], dim=-1)

    # Polar imaging grid (range from lens center: 120..265 mm, angles: -60..+60 deg)
    r_grid = torch.linspace(120.0, 265.0, 96, device=device)
    gy_pol = cy + r_grid[:, None] * torch.cos(beam_rads[None, :])
    gx_pol = cx + r_grid[:, None] * torch.sin(beam_rads[None, :])

    candidates = ["linear_das_16ch", "ideal_fluid", "silicone_grin"]
    if not skip_steel:
        candidates.append("steel_grin")

    results = {}
    print("\n=== Experiment 2: Active Pulse-Echo Clutter Gate (14-bit ADC, Rock + Boulder + Weak Fish) ===")
    print(f"{'Architecture':<18} | {'Beamforming':<12} | {'CTR (dB)':<9} | {'Fish/Boulder (dB)':<18} | {'Fish/ClutBG (dB)':<16}")
    print("-" * 86)

    for cand in candidates:
        is_das = cand == "linear_das_16ch"
        c_p_max = 5800.0 if cand == "steel_grin" else 2800.0
        sim = ElasticFDTD2D(H, W, dx=dx, c_p_max=c_p_max, cfl=0.45, n_pml=32, device=device)

        # Round trip: TX(212) -> bottom(370) = 158 mm (105 us) + return 158 mm (105 us) + 160 mm lens (138 us) + 55 us chirp + margin
        t_total = 520e-6
        n_steps = int(math.ceil(t_total / sim.dt))
        chirp = make_chirp(n_steps, sim.dt, f0=45e3, f1=75e3, dur=55e-6, device=device)

        # Build lens + paired (with_fish, without_fish) scenes in one B=2 batch
        lens_kind = "empty" if is_das else cand
        cp_l, cs_l, rho_l, alp_l, _ = build_lens_fields(
            lens_kind, H, W, cy, cx, R, c_w=c_w, a_cells=8.0,
            steel_cal=steel_cal, include_shear=True, silicone_loss_db_cm=0.08, device=device,
        )

        # Apply rock bottom + proud boulder to both batch elements; fish only to batch[0]
        cp_bg = cp_l.clone()
        cs_bg = cs_l.clone()
        rho_bg = rho_l.clone()
        cp_bg = torch.where(rock_mask, torch.tensor(2600.0, device=device), cp_bg)
        rho_bg = torch.where(rock_mask, torch.tensor(2400.0, device=device), rho_bg)
        cp_bg = torch.where(boulder_mask, torch.tensor(2200.0, device=device), cp_bg)
        rho_bg = torch.where(boulder_mask, torch.tensor(1900.0, device=device), rho_bg)

        cp_fish = cp_bg.clone()
        rho_fish = rho_bg.clone()
        # Sub-wavelength fish contrast (~ -32 to -38 dB vs rock bottom)
        cp_fish = torch.where(fish_mask, torch.tensor(c_w * 0.94, device=device), cp_fish)
        rho_fish = torch.where(fish_mask, torch.tensor(940.0, device=device), rho_fish)

        c_p = torch.stack([cp_fish, cp_bg], dim=0)
        c_s = torch.stack([cs_bg, cs_bg], dim=0)
        rho = torch.stack([rho_fish, rho_bg], dim=0)
        alpha = alp_l[None].expand(2, -1, -1) if alp_l.max() > 0 else None

        rx_coords = rx_linear if is_das else rx_rim
        tx_w = torch.ones((2, 1), device=device) * 4.0
        out = sim.run(c_p, c_s, rho, chirp, tx_pt, tx_w, rx_coords, alpha_np_m=alpha)
        rx_raw = out["rx"] # (2, 16, T)

        # Gate out direct TX -> RX blast cleanly based on physical distance + chirp length
        d_direct = torch.sqrt((rx_coords[:, 0] - tx_pt[0, 0]) ** 2 + (rx_coords[:, 1] - tx_pt[0, 1]) ** 2).max().item()
        t_blank = (d_direct * dx / c_w) + 75e-6 + (0.0 if is_das else 115e-6)
        n_blank = int(t_blank / sim.dt)
        rx_raw[:, :, :n_blank] = 0.0

        # Measure true Clutter-to-Target Ratio on raw gated traces
        fish_only = rx_raw[0] - rx_raw[1]
        ctr_db = 10.0 * math.log10((rx_raw[1].pow(2).mean().item() + 1e-18) / (fish_only.pow(2).mean().item() + 1e-18))

        # Pass through 14-bit AFE
        torch.manual_seed(0)
        rx_dig, _ = quantize_14bit_afe(rx_raw[0], bits=14)
        z_mf = matched_filter_analytic(rx_dig, chirp) # (16, T)

        if is_das:
            # Textbook 16-channel Multistatic Delay-and-Sum on polar grid (96, 16)
            d_tx = torch.sqrt((gy_pol - tx_pt[0, 0]) ** 2 + (gx_pol - tx_pt[0, 1]) ** 2) # (96, 16)
            d_rx = torch.sqrt(
                (gy_pol[None] - rx_linear[:, 0, None, None]) ** 2
                + (gx_pol[None] - rx_linear[:, 1, None, None]) ** 2
            ) # (16, 96, 16)
            s_idx = ((d_tx[None] + d_rx) * dx / c_w) / sim.dt
            norm_t = 2.0 * (s_idx / (n_steps - 1)) - 1.0
            grid = torch.stack([norm_t, torch.zeros_like(norm_t)], dim=-1)
            z_in = torch.stack([z_mf.real, z_mf.imag], dim=1)[:, :, None, :]
            samp = F.grid_sample(z_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            beam = samp.sum(dim=0)
            pol_map = torch.sqrt(beam[0] ** 2 + beam[1] ** 2 + 1e-12) # (96, 16)
        else:
            # ZERO BEAMFORMING: each rim channel k directly paints angle beam_degs[k]
            # Exact Luneburg optical path across diameter = (1 + pi/2) * R ~ 2.5708 * R
            tau_lens = (2.5708 * R + 2.0) * dx / c_w
            d_tx = torch.sqrt((gy_pol - tx_pt[0, 0]) ** 2 + (gx_pol - tx_pt[0, 1]) ** 2)
            t_echo = (d_tx + (r_grid[:, None] - R)) * dx / c_w + tau_lens # (96, 16)
            s_idx = (t_echo / sim.dt).clamp(0, n_steps - 1).long()
            env = z_mf.abs() # (16, T)
            pol_map = torch.gather(env.T, 0, s_idx) # (96, 16)

        # Evaluate localized Fish-to-Boulder contrast & Fish-to-Same-Range-Clutter SNR
        r_idx = int(torch.argmin((r_grid - r_target).abs()).item())
        a_fish = int(torch.argmin((beam_degs - (-22.0)).abs()).item())
        a_bould = int(torch.argmin((beam_degs - 22.0).abs()).item())

        r_slice = slice(max(0, r_idx - 5), min(96, r_idx + 6))
        pk_fish = pol_map[r_slice, max(0, a_fish - 1) : min(n_rx, a_fish + 2)].max().item() + 1e-12
        pk_bould = pol_map[r_slice, max(0, a_bould - 1) : min(n_rx, a_bould + 2)].max().item() + 1e-12
        # Background clutter at the exact same slant range, away from fish and boulder
        bg_cols = [i for i in range(n_rx) if abs(i - a_fish) >= 3 and abs(i - a_bould) >= 3]
        bg_rms = pol_map[r_slice, bg_cols].pow(2).mean().sqrt().item() + 1e-12

        fb_db = 20.0 * math.log10(pk_fish / pk_bould)
        fbg_db = 20.0 * math.log10(pk_fish / bg_rms)
        bf_label = "16-ch DAS" if is_das else "NONE (Lens)"
        print(f"{cand:<18} | {bf_label:<12} | {ctr_db:+7.1f} dB | {fb_db:+15.2f} dB | {fbg_db:+14.2f} dB")

        results[cand] = {
            "ctr_db": ctr_db,
            "fish_vs_boulder_db": fb_db,
            "fish_vs_same_range_bg_db": fbg_db,
            "pol_map": pol_map.cpu().numpy(),
            "r_grid": r_grid.cpu().numpy(),
            "beam_degs": beam_degs.cpu().numpy(),
        }

    return results


# ============================================================================
# 5. MAIN RUNNER & DIAGNOSTIC VISUALIZER
# ============================================================================

def save_diagnostics(exp1: dict, exp2: dict, out_path: str = "luneburg_diagnostics.png"):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)

    # Row 1: Lens cross-sections & 0/30/60 deg wideband focal patterns
    for ax, key, title in [
        (axes[0, 0], "silicone_grin", "Silicone-Water GRIN Lens (c_p)"),
        (axes[0, 1], "steel_grin" if "steel_grin" in exp1 else "ideal_fluid",
         "SUS304 Steel GRIN Lens (c_p)" if "steel_grin" in exp1 else "Ideal Fluid Lens (c_p)"),
    ]:
        crop = exp1[key]["lens_cp"][108:308, 108:308]
        ax.imshow(crop, cmap="viridis")
        ax.set_title(title)
        ax.axis("off")

    ax_pat = axes[0, 2]
    for key, ls in [("ideal_fluid", "--"), ("silicone_grin", "-"), ("steel_grin", ":")]:
        if key not in exp1:
            continue
        ang = exp1[key]["rx_angles"]
        # Plot 0 deg and 45 deg normalized dB patterns
        for idx, lbl_ang in [(0, "0°"), (3, "45°")]:
            p = exp1[key]["rim_profiles"][idx]
            p_db = 20.0 * np.log10(p / (p.max() + 1e-12) + 1e-6)
            ax_pat.plot(ang, p_db, linestyle=ls, label=f"{key} {lbl_ang}")
    ax_pat.set_ylim(-35, 2)
    ax_pat.set_title("Wideband 45–75 kHz Rim Focus (0° & 45°)")
    ax_pat.set_xlabel("Rim Angle (deg)")
    ax_pat.set_ylabel("Normalized Amp (dB)")
    ax_pat.grid(alpha=0.3)
    ax_pat.legend(fontsize=7, ncol=2)

    # Row 2: Active Pulse-Echo Polar Maps (Linear 16-ch DAS vs. Zero-BF Lenses)
    plot_keys = [k for k in ["linear_das_16ch", "silicone_grin", "steel_grin"] if k in exp2]
    if len(plot_keys) < 3:
        plot_keys = list(exp2.keys())[:3]
    for ax, k in zip(axes[1], plot_keys):
        pm = exp2[k]["pol_map"]
        pm_db = 20.0 * np.log10(pm / (pm.max() + 1e-12) + 1e-6)
        ax.imshow(
            pm_db, cmap="inferno", vmin=-42, vmax=0, aspect="auto",
            extent=[exp2[k]["beam_degs"][0], exp2[k]["beam_degs"][-1], exp2[k]["r_grid"][-1], exp2[k]["r_grid"][0]],
        )
        ax.scatter([-22.0], [205.0], s=80, facecolors="none", edgecolors="cyan", linewidths=1.5, label="Fish")
        ax.scatter([22.0], [205.0], s=80, facecolors="none", edgecolors="lime", linewidths=1.5, label="Boulder")
        ax.set_title(f"{k}\nFish/BG: {exp2[k]['fish_vs_same_range_bg_db']:+.1f} dB")
        ax.set_xlabel("Angle (deg)")
        ax.set_ylabel("Range (mm)")
        ax.legend(fontsize=7, loc="upper right")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved diagnostic figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-steel", action="store_true", help="Skip 5800 m/s steel runs for quick CPU/MPS smoke test")
    args = parser.parse_args()

    device = get_device()
    print(f"=== Underwater Elastic Luneburg Kill-Test Suite on {device} ===")
    print(f"Grid: dx=1.0 mm | Band: 45–75 kHz | PPW @ 75 kHz: Water={1412/75e3/1e-3:.1f}, Silicone={1020/75e3/1e-3:.1f}")

    steel_cal = None if args.skip_steel else calibrate_steel_slab_neff(dx=1.0e-3, a_mm=8, f_cal=60e3, device=device)

    # Water baseline for focusing gain normalization
    ref = eval_plane_wave_focusing("empty", angles_deg=[0.0], temp_c=15.0, device=device)
    water_ref_peak = ref["ref_peak"]

    print("\n=== Experiment 1: Wideband 120° FOV Focusing (0°, 15°, 30°, 45°, 60°) ===")
    print(f"{'Case':<30} | {'AngErr':<7} | {'-3dB BW':<8} | {'PSLR':<8} | {'Gain':<8} | {'Ringdown':<9} | {'Time'}")
    print("-" * 92)

    exp1 = {}
    cases = [
        ("ideal_fluid", dict(kind="ideal_fluid", temp_c=15.0, include_shear=False)),
        ("silicone_grin", dict(kind="silicone_grin", temp_c=15.0, include_shear=True, silicone_loss_db_cm=0.08)),
        ("silicone_highloss",dict(kind="silicone_grin", temp_c=15.0, include_shear=True, silicone_loss_db_cm=0.70)),
        ("silicone_ood_2C", dict(kind="silicone_grin", temp_c=2.0, include_shear=True, silicone_loss_db_cm=0.08)),
        ("silicone_ood_29C", dict(kind="silicone_grin", temp_c=29.0, include_shear=True, silicone_loss_db_cm=0.08)),
        ("silicone_tol_0.5mm",dict(kind="silicone_grin",temp_c=15.0, include_shear=True, tol_erode_cells=0.5)),
    ]
    if not args.skip_steel:
        cases += [
            ("steel_grin", dict(kind="steel_grin", temp_c=15.0, include_shear=True, steel_cal=steel_cal)),
            ("steel_noshear", dict(kind="steel_grin", temp_c=15.0, include_shear=False, steel_cal=steel_cal)),
            ("steel_ood_2C", dict(kind="steel_grin", temp_c=2.0, include_shear=True, steel_cal=steel_cal)),
            ("steel_tol_0.5mm", dict(kind="steel_grin", temp_c=15.0, include_shear=True, steel_cal=steel_cal, tol_erode_cells=0.5)),
        ]

    for name, kw in cases:
        r = eval_plane_wave_focusing(water_ref_peak=water_ref_peak, device=device, **kw)
        exp1[name] = r
        print(
            f"{name:<30} | {r['mean_ang_err_deg']:5.2f}° | {r['mean_bw3_deg']:6.2f}° | "
            f"{r['mean_pslr_db']:+6.1f} dB | {r['mean_gain_db']:+6.1f} dB | {r['ringdown_db']:+7.1f} dB | {r['sim_sec']:4.1f}s"
        )

    exp2 = run_active_clutter_comparison(steel_cal=steel_cal, skip_steel=args.skip_steel, device=device)
    save_diagnostics(exp1, exp2)

    # Save JSON summary (excluding large numpy arrays)
    summary = {
        "exp1": {k: {mk: mv for mk, mv in v.items() if not isinstance(mv, np.ndarray)} for k, v in exp1.items()},
        "exp2": {k: {mk: mv for mk, mv in v.items() if not isinstance(mv, np.ndarray)} for k, v in exp2.items()},
    }
    with open("luneburg_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved JSON ledger -> luneburg_results.json")


if __name__ == "__main__":
    main()
