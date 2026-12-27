# elastic.py
import math
import torch
import torch.nn.functional as F
from engine import get_device, make_sponge_mask


class ElasticFDTD2D:
    """
    2D Virieux staggered-grid velocity-stress P-SV elastic FDTD verifier.
    Accurately models fluid-solid coupling (water c_s=0 <-> brass c_s=2100 m/s)
    via harmonic-mean shear modulus on half-integer shear nodes.
    """

    def __init__(
        self,
        h: int = 256,
        w: int = 256,
        dx: float = 2.0e-3,
        c_p_max: float = 4400.0,
        cfl: float = 0.45,
        n_pml: int = 24,
        free_surface_top: bool = False,
        device: torch.device | None = None,
    ):
        self.h = h
        self.w = w
        self.dx = dx
        self.dt = cfl * dx / (c_p_max * math.sqrt(2.0))
        self.free_surface_top = free_surface_top
        self.device = device or get_device()

        self.damp_p = make_sponge_mask(
            h, w, n_pml, self.dt, dx, 1500.0, free_surface_top, self.device
        )[None, :, :]
        self.damp_vx = 0.5 * (self.damp_p[:, :, :-1] + self.damp_p[:, :, 1:])
        self.damp_vy = 0.5 * (self.damp_p[:, :-1, :] + self.damp_p[:, 1:, :])
        self.damp_sxy = 0.25 * (
            self.damp_p[:, :-1, :-1] + self.damp_p[:, :-1, 1:]
            + self.damp_p[:, 1:, :-1] + self.damp_p[:, 1:, 1:]
        )

    @torch.no_grad()
    def forward(
        self,
        c_p: torch.Tensor, # (B, H, W) compressional speed [m/s]
        c_s: torch.Tensor, # (B, H, W) shear speed [m/s] (0 in water, ~2100 in brass)
        rho: torch.Tensor, # (B, H, W) density [kg/m^3]
        tx_wave: torch.Tensor, # (B, N_tx, T)
        tx_coords: torch.Tensor, # (N_tx, 2) int/float [y, x]
        rx_coords: torch.Tensor, # (N_rx, 2) int/float [y, x]
        cavity_bbox: tuple[int, int, int, int] | None = None,
    ):
        B, H, W = c_p.shape
        dt_dx = self.dt / self.dx

        mu = rho * (c_s * c_s)
        lam = (rho * (c_p * c_p) - 2.0 * mu).clamp(min=0.0)
        lam_2mu = lam + 2.0 * mu

        # Arithmetic-mean density on velocity faces
        b_x = 1.0 / (0.5 * (rho[:, :, :-1] + rho[:, :, 1:]))
        b_y = 1.0 / (0.5 * (rho[:, :-1, :] + rho[:, 1:, :]))

        # Harmonic-mean shear modulus on (i+1/2, j+1/2) nodes -> exact 0 at fluid boundaries
        m00, m01 = mu[:, :-1, :-1], mu[:, :-1, 1:]
        m10, m11 = mu[:, 1:, :-1], mu[:, 1:, 1:]
        solid = (m00 > 0) & (m01 > 0) & (m10 > 0) & (m11 > 0)
        inv_sum = (
            1.0 / m00.clamp(min=1.0) + 1.0 / m01.clamp(min=1.0)
            + 1.0 / m10.clamp(min=1.0) + 1.0 / m11.clamp(min=1.0)
        )
        mu_xy = torch.where(solid, 4.0 / inv_sum, torch.zeros_like(m00))

        sxx = torch.zeros((B, H, W), device=self.device, dtype=c_p.dtype)
        syy = torch.zeros((B, H, W), device=self.device, dtype=c_p.dtype)
        sxy = torch.zeros((B, H - 1, W - 1), device=self.device, dtype=c_p.dtype)
        vx = torch.zeros((B, H, W - 1), device=self.device, dtype=c_p.dtype)
        vy = torch.zeros((B, H - 1, W), device=self.device, dtype=c_p.dtype)

        tx_c = tx_coords.long().to(self.device)
        rx_c = rx_coords.long().to(self.device)
        tx_idx = (tx_c[:, 0] * W + tx_c[:, 1])[None, :].expand(B, -1)
        rx_idx = (rx_c[:, 0] * W + rx_c[:, 1])[None, :].expand(B, -1)

        T = tx_wave.shape[-1]
        rx_out = torch.empty((B, rx_c.shape[0], T), device=self.device, dtype=c_p.dtype)
        cav_energy = torch.zeros(T, device=self.device) if cavity_bbox is not None else None

        for t in range(T):
            # 1. Velocity update from stress divergence
            dsxx_dx = sxx[:, :, 1:] - sxx[:, :, :-1]
            dsxy_dy = F.pad(sxy[:, 1:, :] - sxy[:, :-1, :], (0, 0, 1, 1))
            vx = self.damp_vx * (vx + dt_dx * b_x * (dsxx_dx + dsxy_dy))

            dsyy_dy = syy[:, 1:, :] - syy[:, :-1, :]
            dsxy_dx = F.pad(sxy[:, :, 1:] - sxy[:, :, :-1], (1, 1, 0, 0))
            vy = self.damp_vy * (vy + dt_dx * b_y * (dsyy_dy + dsxy_dx))

            # 2. Stress update from velocity gradients
            dvx_dx = F.pad(vx[:, :, 1:] - vx[:, :, :-1], (1, 1, 0, 0))
            dvy_dy = F.pad(vy[:, 1:, :] - vy[:, :-1, :], (0, 0, 1, 1))
            sxx = self.damp_p * (sxx + dt_dx * (lam_2mu * dvx_dx + lam * dvy_dy))
            syy = self.damp_p * (syy + dt_dx * (lam * dvx_dx + lam_2mu * dvy_dy))

            dvx_dy = vx[:, 1:, :] - vx[:, :-1, :]
            dvy_dx = vy[:, :, 1:] - vy[:, :, :-1]
            sxy = self.damp_sxy * (sxy + dt_dx * mu_xy * (dvx_dy + dvy_dx))

            # 3. Explosive pressure source (p = -0.5 * (sxx + syy))
            src = torch.zeros((B, H * W), device=self.device, dtype=c_p.dtype)
            src.scatter_add_(1, tx_idx, tx_wave[:, :, t])
            src_2d = src.view(B, H, W)
            sxx = sxx - src_2d
            syy = syy - src_2d

            if self.free_surface_top:
                sxx[:, 0, :] = 0.0
                syy[:, 0, :] = 0.0
                sxy[:, 0, :] = 0.0

            p_now = -0.5 * (sxx + syy)
            rx_out[:, :, t] = p_now.view(B, -1).gather(1, rx_idx)

            if cav_energy is not None:
                y0, y1, x0, x1 = cavity_bbox
                cav_energy[t] = (p_now[:, y0:y1, x0:x1] ** 2).mean()

        return (rx_out, cav_energy) if cav_energy is not None else rx_out


def perturb_cavity_cnc(binary_mask: torch.Tensor, mode: str = "erode", shift_yx: tuple[int, int] = (0, 0)):
    """
    Simulates real CNC machining tolerance (+/- 1 cell wall error) & potting alignment offset.
    binary_mask: (1, H_p, W_p) in {0, 1}.
    """
    m = binary_mask[None] # (1, 1, Hp, Wp)
    if mode == "dilate":
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
    elif mode == "erode":
        m = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
    if shift_yx != (0, 0):
        m = torch.roll(m, shifts=shift_yx, dims=(-2, -1))
    return m[0]


def ringdown_decay_db(cav_energy: torch.Tensor, early_end: int = 160, late_start: int = 240) -> float:
    """Measures how much acoustic energy remains trapped inside brass after T/R blanking (target < -35 dB)."""
    e_early = cav_energy[:early_end].max().item() + 1e-18
    e_late = cav_energy[late_start : late_start + 120].mean().item() + 1e-18
    return 10.0 * math.log10(e_late / e_early)
