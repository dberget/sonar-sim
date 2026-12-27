# exp_multipath.py
import math
import torch
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from afe import RealismAFE
from models import SonarHeatmapNet, focal_dice_loss, make_target_heatmap


def build_shallow_waveguide_batch(
    B: int, H: int = 128, W: int = 192, n_pml: int = 20, use_mirror: bool = True,
    device: torch.device = torch.device("cpu"), seed: int | None = None,
):
    """Shallow horizontal waveguide with wavy surface mirror, hard bottom, and 1-2 fish."""
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    c_w = 1480.0 + 25.0 * torch.rand((B, 1, 1), device=device, generator=gen)
    c = c_w.expand(B, H, W).clone()
    rho = torch.full((B, H, W), 1000.0, device=device)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # Randomized wavy water surface (exact Dirichlet mirror where water_mask == 0)
    if use_mirror:
        amp = 2.5 * torch.rand((B, 1, 1), device=device, generator=gen)
        k_wave = 0.04 + 0.05 * torch.rand((B, 1, 1), device=device, generator=gen)
        phi = 2 * math.pi * torch.rand((B, 1, 1), device=device, generator=gen)
        y_surf = 22.0 + amp * torch.sin(k_wave * xx[None] + phi)
        water_mask = (yy[None] > y_surf).float()
    else:
        water_mask = None

    # Hard shallow bottom (y ~ 96-104)
    y_bot = 96.0 + 8.0 * torch.rand((B, 1, 1), device=device, generator=gen)
    bot_mask = yy[None] >= y_bot
    c = torch.where(bot_mask, torch.full_like(c, 2500.0), c)
    rho = torch.where(bot_mask, torch.full_like(rho, 2200.0), rho)

    # Place 2 fish at random (y, x) inside ROI y=[32..88], x=[68..152]
    fish_xy = torch.zeros((B, 2, 2), device=device)
    for b in range(B):
        for k in range(2):
            fy = int(torch.randint(34, 86, (1,), device=device, generator=gen))
            fx = int(torch.randint(70, 148, (1,), device=device, generator=gen))
            fish_xy[b, k, 0], fish_xy[b, k, 1] = fy, fx
            fm = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 2.2**2
            c[b] = torch.where(fm, c_w[b, 0, 0] * 0.90, c[b])
            rho[b] = torch.where(fm, torch.tensor(900.0, device=device), rho[b])

    return c, rho, water_mask, fish_xy


def train_multipath_arm(use_mirror: bool, steps: int = 80, B: int = 8):
    device = get_device()
    H, W = 128, 192
    roi = (28, 92, 64, 156)

    # When use_mirror=True, top sponge is turned off so the wavy water_mask acts as a real mirror
    sim = AcousticFDTD2D(
        h=H, w=W, dx=2.0e-3, c_max=2600.0, cfl=0.45, n_pml=20,
        free_surface_top=use_mirror, device=device,
    )
    n_steps = 1250
    afe = RealismAFE(dt=sim.dt, f_center=130e3, adc_bits=14, v_ref=0.08).to(device)

    # Single element looking sideways — zero native elevation aperture!
    tx_coords = torch.tensor([[56.0, 32.0]], device=device)
    pulse = ricker_or_chirp(n_steps, sim.dt, f0=80e3, f1=180e3, pulse_dur=32e-6, device=device)
    tx_wave = pulse[None, None, :].repeat(B, 1, 1)

    model = SonarHeatmapNet(n_rx=1, out_h=64, out_w=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    tag = "Wavy-Mirror" if use_mirror else "Absorbing-Control"
    for it in range(1, steps + 1):
        with torch.no_grad():
            c, rho, wmask, fish_xy = build_shallow_waveguide_batch(B, H, W, use_mirror=use_mirror, device=device)
            rx = sim.forward(c, rho, tx_wave, tx_coords, tx_coords, water_mask=wmask, use_checkpoint=False)
            rx_dig, _ = afe(rx[:, :, 160:])
            target_map = make_target_heatmap(fish_xy, roi, out_h=64, out_w=64, sigma=2.2)

        logits = model(rx_dig)
        loss = focal_dice_loss(logits, target_map)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 20 == 0:
            # Evaluate vertical (y) vs horizontal (x) peak accuracy
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                pred_flat = probs.view(B, -1).argmax(dim=-1)
                py = (pred_flat // 64).float() / 63.0 * (roi[1] - roi[0]) + roi[0]
                px = (pred_flat % 64).float() / 63.0 * (roi[3] - roi[2]) + roi[2]
                # Distance to nearest ground-truth fish
                d_y = (py[:, None] - fish_xy[..., 0]).abs().min(dim=-1).values.mean().item() * 2.0
                d_x = (px[:, None] - fish_xy[..., 1]).abs().min(dim=-1).values.mean().item() * 2.0
                print(f"[{tag:17s}] Step {it:03d} | Loss={loss.item():.3f} | Depth(Y) Err={d_y:4.1f} mm | Range(X) Err={d_x:4.1f} mm")

    return model, sim, afe, roi


if __name__ == "__main__":
    print("--- Running Paired Shallow-Water Multipath Mirror Kill Test ---")
    train_multipath_arm(use_mirror=False, steps=60, B=8) # Should nail Range(X), fail Depth(Y)
    train_multipath_arm(use_mirror=True, steps=60, B=8) # Should crush Depth(Y) using mirror ghosts
