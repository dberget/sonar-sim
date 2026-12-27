# scenes.py
import math
import torch


def freshwater_sound_speed(temp_c: torch.Tensor) -> torch.Tensor:
    """Bilaniuk-Wong / Marczak approximation for freshwater [m/s] across 0-30 C."""
    return 1402.39 + 5.038 * temp_c - 0.0581 * (temp_c**2) + 3.34e-4 * (temp_c**3)


def build_lake_batch(
    batch_size: int,
    h: int = 256,
    w: int = 256,
    n_pml: int = 24,
    temp_range: tuple[float, float] = (5.0, 25.0),
    fish_contrast_scale: float = 0.06, # Tune down to hit -40 to -45 dB vs bottom!
    device: torch.device = torch.device("cpu"),
    seed: int | None = None,
):
    """
    Returns batched (c, rho, fish_xy, rock_mask, fish_mask, temp_c).
    Transducer sits near top center (y = n_pml + 6, x = w // 2).
    """
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    temp_c = temp_range[0] + (temp_range[1] - temp_range[0]) * torch.rand(
        batch_size, device=device, generator=gen
    )
    c_w = freshwater_sound_speed(temp_c)[:, None, None] # (B, 1, 1)

    c = c_w.expand(batch_size, h, w).clone()
    rho = torch.full((batch_size, h, w), 1000.0, device=device)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # 1. Hard rocky bottom (0 dB reference clutter) with random slope & undulations
    base_depth = torch.randint(int(h * 0.68), int(h * 0.78), (batch_size,), device=device, generator=gen).float()
    slope = (torch.rand(batch_size, device=device, generator=gen) - 0.5) * 0.18
    phase = torch.rand(batch_size, device=device, generator=gen) * 2 * math.pi
    bottom_y = (
        base_depth[:, None, None]
        + slope[:, None, None] * (xx[None, :, :] - w / 2)
        + 6.0 * torch.sin(xx[None, :, :] * 0.05 + phase[:, None, None])
    )
    rock_mask = yy[None, :, :] >= bottom_y
    c = torch.where(rock_mask, torch.full_like(c, 2600.0), c)
    rho = torch.where(rock_mask, torch.full_like(rho, 2400.0), rho)

    # 2. Submerged boulder / timber limb sitting proudly above the bottom (-10 to -15 dB)
    clutter_mask = torch.zeros((batch_size, h, w), dtype=torch.bool, device=device)
    fish_mask = torch.zeros((batch_size, h, w), dtype=torch.bool, device=device)
    fish_xy = torch.zeros((batch_size, 2), device=device)

    for b in range(batch_size):
        # Place a boulder/stump in the mid-field
        cx = int(torch.randint(n_pml + 40, w - n_pml - 40, (1,), device=device, generator=gen))
        cy = int(bottom_y[b, 0, cx].item()) - 14
        r_clut = 10.0
        cm = ((yy - cy) ** 2 + (xx - cx) ** 2) <= r_clut**2
        clutter_mask[b] = cm
        c[b] = torch.where(cm, torch.tensor(2200.0, device=device), c[b])
        rho[b] = torch.where(cm, torch.tensor(1900.0, device=device), rho[b])

        # Place fish target (optionally close to clutter to stress-test separation)
        fx = int(torch.randint(n_pml + 35, w - n_pml - 35, (1,), device=device, generator=gen))
        max_fy = max(n_pml + 55, int(bottom_y[b, 0, fx].item()) - 18)
        fy = int(torch.randint(n_pml + 45, max_fy, (1,), device=device, generator=gen))
        fish_xy[b, 0] = fy
        fish_xy[b, 1] = fx

        # Soft sub-wavelength target: scaled density/speed perturbation lets us dial exact TS (-45 dB)
        fm = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 2.2**2
        fish_mask[b] = fm
        c[b] = torch.where(fm, c_w[b, 0, 0] * (1.0 - fish_contrast_scale), c[b])
        rho[b] = torch.where(fm, torch.tensor(1000.0 * (1.0 - fish_contrast_scale), device=device), rho[b])

    return c, rho, fish_xy, (rock_mask | clutter_mask), fish_mask, temp_c


@torch.no_grad()
def measure_ctr_db(sim, c, rho, fish_mask, tx_wave, tx_coords, rx_coords) -> float:
    """
    Measures true Clutter-to-Target Ratio (dB) by running a paired scene with and without the fish.
    Always check this first so you know you are actually testing a -40 dB target.
    """
    rx_with = sim.forward(c, rho, tx_wave, tx_coords, rx_coords, use_checkpoint=False)
    c_nofish = torch.where(fish_mask, c[:, :1, :1], c)
    rho_nofish = torch.where(fish_mask, torch.full_like(rho, 1000.0), rho)
    rx_without = sim.forward(c_nofish, rho_nofish, tx_wave, tx_coords, rx_coords, use_checkpoint=False)

    fish_echo = rx_with - rx_without
    # Mask out the direct TX-to-RX blast (first 180 steps) so we compare actual echoes
    t_gate = 180
    e_clutter = rx_without[:, :, t_gate:].pow(2).mean().item() + 1e-18
    e_fish = fish_echo[:, :, t_gate:].pow(2).mean().item() + 1e-18
    return 10.0 * math.log10(e_clutter / e_fish)
