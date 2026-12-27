# exp_cavity.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from scenes import build_lake_batch


class CavityMask(nn.Module):
    """Differentiable brass-vs-water voxel patch with temperature annealing toward binary CNC metal."""

    def __init__(self, patch_h: int = 18, patch_w: int = 48):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(1, patch_h, patch_w) * 0.25)

    def forward(self, beta: float = 2.0):
        # Smoothly binarize via steep sigmoid as training progresses (beta: 1 -> 12)
        m = torch.sigmoid(beta * self.logits)
        # Water (1500 m/s, 1000 kg/m^3) <-> Brass (4400 m/s, 8500 kg/m^3)
        c_patch = 1500.0 + m * (4400.0 - 1500.0)
        rho_patch = 1000.0 + m * (8500.0 - 1000.0)
        # Total variation penalty encourages clean, machinable CNC channels instead of 1-pixel dust
        tv = (m[:, 1:, :] - m[:, :-1, :]).abs().mean() + (m[:, :, 1:] - m[:, :, :-1]).abs().mean()
        return c_patch, rho_patch, tv


class EchoDecoder(nn.Module):
    """Lightweight 1D-CNN mapping 4-channel raw RF echoes -> predicted fish (y, x) normalized [0, 1]."""

    def __init__(self, n_rx: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_rx, 32, kernel_size=15, stride=2, padding=7),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(128 * 8, 128),
            nn.GELU(),
            nn.Linear(128, 2),
            nn.Sigmoid(),
        )

    def forward(self, rx: torch.Tensor) -> torch.Tensor:
        # Log-compression (Time-Gain Control proxy) so -45 dB fish echoes aren't crushed by 0 dB bottom
        rx_comp = torch.sign(rx) * torch.log1p(torch.abs(rx) * 1e4)
        return self.net(rx_comp)


def main():
    device = get_device()
    print(f"Running End-to-End Brass Cavity Co-Design on: {device}")

    H, W = 256, 256
    sim = AcousticFDTD2D(h=H, w=W, dx=2.0e-3, c_max=4400.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 900 # Sufficient for round-trip in 0.51 m grid with brass c_max=4400
    B = 8 # Increase to 16-32 on an RTX 4090 / A100

    # Transducer sits at y=28; brass cavity occupies y=[31..49], x=[104..152]
    tx_coords = torch.tensor([[28, 128]], dtype=torch.long)
    rx_coords = torch.tensor([[28, 112], [28, 122], [28, 134], [28, 144]], dtype=torch.long)
    y0, y1, x0, x1 = 31, 49, 104, 152

    pulse = ricker_or_chirp(n_steps, sim.dt, f0=75e3, f1=175e3, pulse_dur=40e-6, device=device)
    tx_wave = pulse[None, None, :].repeat(B, 1, 1)

    cavity = CavityMask(y1 - y0, x1 - x0).to(device)
    decoder = EchoDecoder(n_rx=4).to(device)
    opt = torch.optim.AdamW(
        [{"params": cavity.parameters(), "lr": 5e-2}, {"params": decoder.parameters(), "lr": 1e-3}]
    )

    for it in range(1, 101):
        beta = 1.0 + 10.0 * (it / 100.0) # Anneal cavity toward binary brass/water
        c_scene, rho_scene, fish_xy, _, _, _ = build_lake_batch(
            batch_size=B, h=H, w=W, temp_range=(5.0, 25.0), fish_contrast_scale=0.08, device=device
        )

        # Splice differentiable brass mask into scene without in-place mutation of leaf tensors
        c_patch, rho_patch, tv_loss = cavity(beta=beta)
        mask_pad = torch.zeros((1, H, W), device=device)
        mask_pad[:, y0:y1, x0:x1] = 1.0
        c_pad = F.pad(c_patch, (x0, W - x1, y0, H - y1))
        rho_pad = F.pad(rho_patch, (x0, W - x1, y0, H - y1))

        c_full = c_scene * (1.0 - mask_pad) + c_pad * mask_pad
        rho_full = rho_scene * (1.0 - mask_pad) + rho_pad * mask_pad

        rx = sim.forward(
            c_full, rho_full, tx_wave, tx_coords, rx_coords, chunk_size=64, use_checkpoint=True
        )

        # Gate out direct TX-to-RX ringdown through the brass block (first 220 steps)
        rx_echoes = rx[:, :, 220:]
        # Add realistic thermal ADC noise floor (~ -60 dB)
        rx_noisy = rx_echoes + 1e-5 * torch.randn_like(rx_echoes)

        pred_norm = decoder(rx_noisy)
        target_norm = torch.stack([fish_xy[:, 0] / H, fish_xy[:, 1] / W], dim=-1)

        loc_loss = F.smooth_l1_loss(pred_norm, target_norm)
        loss = loc_loss + 0.02 * tv_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 10 == 0:
            err_mm = (pred_norm - target_norm).mul(torch.tensor([H, W], device=device)).norm(dim=-1).mean().item() * 2.0
            print(f"Iter {it:03d} | beta={beta:4.1f} | Loc Loss={loc_loss.item():.4f} | Mean Err={err_mm:5.1f} mm")


if __name__ == "__main__":
    main()
