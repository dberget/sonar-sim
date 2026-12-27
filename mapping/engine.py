# engine.py
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_sponge_mask(
    h: int,
    w: int,
    n_pml: int,
    dt: float,
    dx: float,
    c_ref: float = 1500.0,
    free_surface_top: bool = False,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Cubic absorbing sponge around boundaries (optional Dirichlet top mirror)."""
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)

    d_top = torch.zeros_like(y) if free_surface_top else torch.clamp(n_pml - y, min=0.0)
    d_bot = torch.clamp(y - (h - 1 - n_pml), min=0.0)
    d_left = torch.clamp(n_pml - x, min=0.0)
    d_right = torch.clamp(x - (w - 1 - n_pml), min=0.0)

    dy = torch.maximum(d_top, d_bot)[:, None] / max(n_pml, 1)
    dx_d = torch.maximum(d_left, d_right)[None, :] / max(n_pml, 1)

    sigma_max = 10.0 * c_ref / (max(n_pml, 1) * dx)
    sigma = sigma_max * (dy**3 + dx_d**3)
    return torch.exp(-sigma * dt) # shape (H, W)


def ricker_or_chirp(
    n_steps: int,
    dt: float,
    f0: float,
    f1: float | None = None,
    pulse_dur: float | None = None,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Generates a broadband windowed LFM CHIRP (or Ricker if f1 is None)."""
    t = torch.arange(n_steps, device=device, dtype=torch.float32) * dt
    if f1 is None:
        t0 = 1.5 / f0
        a = (math.pi * f0 * (t - t0)) ** 2
        return (1.0 - 2.0 * a) * torch.exp(-a)

    dur = pulse_dur or (4.0 / f0)
    mask = (t <= dur).float()
    win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * (t / dur).clamp(0, 1))) * mask
    phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) / dur * t**2)
    return torch.sin(phase) * win


class AcousticFDTD2D:
    """
    Batched differentiable 2D staggered-grid variable-density acoustic simulator.
    Linear acoustics is scale-invariant: scaling dx by s and f by 1/s gives identical wave physics.
    """

    def __init__(
        self,
        h: int = 256,
        w: int = 256,
        dx: float = 2.0e-3, # 2 mm grid -> 0.51 m x 0.51 m scaled tank
        c_max: float = 4400.0, # Set to max material speed (4400 m/s for brass, 2600 for rock)
        cfl: float = 0.45, # Conservative for high density-contrast stability
        n_pml: int = 24,
        free_surface_top: bool = False,
        device: torch.device | None = None,
    ):
        self.h = h
        self.w = w
        self.dx = dx
        self.c_max = c_max
        self.dt = cfl * dx / (c_max * math.sqrt(2.0))
        self.n_pml = n_pml
        self.free_surface_top = free_surface_top
        self.device = device or get_device()

        self.damp_p = make_sponge_mask(
            h, w, n_pml, self.dt, dx, 1500.0, free_surface_top, self.device
        )[None, :, :]
        self.damp_vx = 0.5 * (self.damp_p[:, :, :-1] + self.damp_p[:, :, 1:])
        self.damp_vy = 0.5 * (self.damp_p[:, :-1, :] + self.damp_p[:, 1:, :])

    def _bilinear_stencil(self, coords: torch.Tensor, B: int, W: int):
        """Maps float coords (N, 2) or (B, N, 2) -> 4 flat indices and 4 bilinear weights."""
        if coords.ndim == 2:
            coords = coords[None, :, :].expand(B, -1, -1)
        coords = coords.to(self.device, dtype=torch.float32)
        y = coords[..., 0].clamp(1.0, self.h - 2.001)
        x = coords[..., 1].clamp(1.0, self.w - 2.001)
        y0, x0 = y.floor().long(), x.floor().long()
        wy, wx = y - y0.float(), x - x0.float()

        i00 = y0 * W + x0
        idxs = (i00, i00 + 1, i00 + W, i00 + W + 1)
        ws = ((1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx)
        return idxs, ws

    def _run_chunk(
        self, p, vx, vy, K, b_x, b_y, tx_chunk, tx_idxs, tx_ws, rx_idxs, rx_ws, water_mask, record_energy
    ):
        B = p.shape[0]
        dt_dx = self.dt / self.dx
        rx_list = []
        energy = torch.zeros_like(p) if record_energy else None

        for t in range(tx_chunk.shape[-1]):
            vx = self.damp_vx * (vx - dt_dx * b_x * (p[:, :, 1:] - p[:, :, :-1]))
            vy = self.damp_vy * (vy - dt_dx * b_y * (p[:, 1:, :] - p[:, :-1, :]))

            div_in = (vx[:, 1:-1, 1:] - vx[:, 1:-1, :-1]) + (vy[:, 1:, 1:-1] - vy[:, :-1, 1:-1])
            div = F.pad(div_in, (1, 1, 1, 1))
            p = self.damp_p * (p - dt_dx * K * div)

            src = torch.zeros((B, self.h * self.w), device=p.device, dtype=p.dtype)
            val = tx_chunk[:, :, t]
            for idx, w in zip(tx_idxs, tx_ws):
                src = src.scatter_add(1, idx, val * w)
            p = p + src.view(B, self.h, self.w)

            if water_mask is not None:
                p = p * water_mask # Exact Dirichlet mirror on wavy air-water boundary

            p_flat = p.view(B, -1)
            rx_t = sum(p_flat.gather(1, idx) * w for idx, w in zip(rx_idxs, rx_ws))
            rx_list.append(rx_t)
            if record_energy:
                energy = energy + p * p

        rx_chunk = torch.stack(rx_list, dim=-1)
        return (p, vx, vy, rx_chunk, energy) if record_energy else (p, vx, vy, rx_chunk)

    def forward(
        self, c, rho, tx_wave, tx_coords, rx_coords,
        water_mask: torch.Tensor | None = None,
        chunk_size: int = 64, use_checkpoint: bool = True, record_energy: bool = False,
    ):
        B, H, W = c.shape
        K = rho * (c * c)
        b_x = 1.0 / (0.5 * (rho[:, :, :-1] + rho[:, :, 1:]))
        b_y = 1.0 / (0.5 * (rho[:, :-1, :] + rho[:, 1:, :]))

        p = torch.zeros((B, H, W), device=self.device, dtype=c.dtype)
        vx = torch.zeros((B, H, W - 1), device=self.device, dtype=c.dtype)
        vy = torch.zeros((B, H - 1, W), device=self.device, dtype=c.dtype)

        tx_idxs, tx_ws = self._bilinear_stencil(tx_coords, B, W)
        rx_idxs, rx_ws = self._bilinear_stencil(rx_coords, B, W)
        if water_mask is None and self.free_surface_top:
            water_mask = torch.ones((1, H, W), device=self.device, dtype=c.dtype)
            water_mask[:, 0, :] = 0.0

        T = tx_wave.shape[-1]
        rx_chunks = []
        total_energy = torch.zeros_like(p) if record_energy else None

        for t0 in range(0, T, chunk_size):
            tx_c = tx_wave[:, :, t0 : min(t0 + chunk_size, T)]
            need_grad = c.requires_grad or rho.requires_grad or tx_wave.requires_grad
            if use_checkpoint and need_grad:
                out = checkpoint(
                    self._run_chunk,
                    p, vx, vy, K, b_x, b_y, tx_c, tx_idxs, tx_ws, rx_idxs, rx_ws, water_mask, record_energy,
                    use_reentrant=False,
                )
            else:
                out = self._run_chunk(
                    p, vx, vy, K, b_x, b_y, tx_c, tx_idxs, tx_ws, rx_idxs, rx_ws, water_mask, record_energy
                )
            if record_energy:
                p, vx, vy, rx_c, e_c = out
                total_energy = total_energy + e_c
            else:
                p, vx, vy, rx_c = out
            rx_chunks.append(rx_c)

        rx_traces = torch.cat(rx_chunks, dim=-1)
        return (rx_traces, total_energy) if record_energy else rx_traces
