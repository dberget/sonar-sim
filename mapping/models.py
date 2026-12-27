# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SonarHeatmapNet(nn.Module):
    """Maps raw multi-channel RF traces (B, N_rx, T) -> 2D occupancy logits (B, 1, 64, 64)."""

    def __init__(self, n_rx: int = 4, out_h: int = 64, out_w: int = 64):
        super().__init__()
        self.out_h = out_h
        self.out_w = out_w

        self.enc1d = nn.Sequential(
            nn.Conv1d(n_rx, 32, kernel_size=15, stride=2, padding=7),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32), # 32 coarse range bins
        )

        # Bridge 1D range features -> 2D (16 angle/depth bins x 32 range bins)
        self.to_2d = nn.Conv1d(128, 32 * 16, kernel_size=1)

        self.dec2d = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1), # 32 x 64
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)), # 64 x 64
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, rx: torch.Tensor) -> torch.Tensor:
        # Signed log compression preserves phase sign while lifting weak targets
        x = torch.sign(rx) * torch.log1p(torch.abs(rx) * 2e3)
        feat = self.enc1d(x) # (B, 128, 32)
        grid = self.to_2d(feat).view(-1, 32, 16, 32)
        logits = self.dec2d(grid) # (B, 1, 64, 64)
        if logits.shape[-2:] != (self.out_h, self.out_w):
            logits = F.interpolate(logits, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False)
        return logits


def make_target_heatmap(
    fish_xy: torch.Tensor,
    roi: tuple[int, int, int, int], # (y0, y1, x0, x1)
    out_h: int = 64,
    out_w: int = 64,
    sigma: float = 2.0,
) -> torch.Tensor:
    """Renders Gaussian target blobs on (B, 1, out_h, out_w). Supports (B, 2) or (B, K, 2)."""
    if fish_xy.ndim == 2:
        fish_xy = fish_xy[:, None, :]
    B, K, _ = fish_xy.shape
    y0, y1, x0, x1 = roi
    device = fish_xy.device

    gy = torch.linspace(y0, y1, out_h, device=device)[None, None, :, None]
    gx = torch.linspace(x0, x1, out_w, device=device)[None, None, None, :]
    fy = fish_xy[..., 0][:, :, None, None]
    fx = fish_xy[..., 1][:, :, None, None]

    dy_px = (gy - fy) / ((y1 - y0) / out_h)
    dx_px = (gx - fx) / ((x1 - x0) / out_w)
    blobs = torch.exp(-0.5 * (dy_px**2 + dx_px**2) / (sigma**2))
    return blobs.max(dim=1, keepdim=True).values


def focal_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Balances extreme foreground sparsity (tiny fish in huge water column)."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.where(target > 0.2, probs, 1.0 - probs)
    focal = ((1.0 - pt) ** 2.0 * bce).mean()

    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    dice = 1.0 - (2.0 * inter / denom).mean()
    return focal * 10.0 + dice
