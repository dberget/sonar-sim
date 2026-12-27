# realism.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scenes import freshwater_sound_speed


def build_hard_lake_batch(
    batch_size: int,
    h: int = 256,
    w: int = 256,
    n_pml: int = 24,
    temp_range: tuple[float, float] = (5.0, 25.0),
    n_fish_range: tuple[int, int] = (0, 3), # Includes 0-fish empty scenes for FAR calibration
    fish_contrast_scale: float = 0.05,
    thermocline: bool = True,
    bubbles: bool = True,
    device: torch.device = torch.device("cpu"),
    seed: int | None = None,
):
    """
    Adversarial freshwater batch with thermocline gradient, surface bubbles,
    hard sloped rock bottom, proud timber/boulder clutter, and 0..K fish.
    """
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    t_surf = temp_range[0] + (temp_range[1] - temp_range[0]) * torch.rand(batch_size, device=device, generator=gen)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    # 1. Layered thermocline (e.g., warm epilimnion dropping 4-11 C across mid-depth)
    if thermocline:
        t_drop = 4.0 + 7.0 * torch.rand(batch_size, device=device, generator=gen)
        y_thermo = h * (0.35 + 0.20 * torch.rand(batch_size, device=device, generator=gen))
        temp_grid = t_surf[:, None, None] - t_drop[:, None, None] * torch.sigmoid(
            (yy[None] - y_thermo[:, None, None]) / 8.0
        )
        temp_grid = temp_grid.clamp(min=2.0)
    else:
        temp_grid = t_surf[:, None, None].expand(batch_size, h, w)

    c_w = freshwater_sound_speed(temp_grid)
    c = c_w.clone()
    rho = torch.full((batch_size, h, w), 1000.0, device=device)

    # 2. Hard rocky bottom (0 dB reference clutter)
    base_depth = torch.randint(int(h * 0.68), int(h * 0.78), (batch_size,), device=device, generator=gen).float()
    slope = (torch.rand(batch_size, device=device, generator=gen) - 0.5) * 0.20
    phase = torch.rand(batch_size, device=device, generator=gen) * 2.0 * math.pi
    bottom_y = (
        base_depth[:, None, None]
        + slope[:, None, None] * (xx[None] - w / 2.0)
        + 6.5 * torch.sin(xx[None] * 0.055 + phase[:, None, None])
    )
    rock_mask = yy[None] >= bottom_y
    c = torch.where(rock_mask, torch.full_like(c, 2600.0), c)
    rho = torch.where(rock_mask, torch.full_like(rho, 2400.0), rho)

    clutter_mask = torch.zeros((batch_size, h, w), dtype=torch.bool, device=device)
    fish_mask = torch.zeros((batch_size, h, w), dtype=torch.bool, device=device)
    max_k = max(n_fish_range[1], 1)
    fish_xy = torch.full((batch_size, max_k, 2), -1.0, device=device)
    fish_counts = torch.zeros(batch_size, dtype=torch.long, device=device)

    for b in range(batch_size):
        # 3. Proud boulder / submerged stump
        cx = int(torch.randint(n_pml + 42, w - n_pml - 42, (1,), device=device, generator=gen))
        cy = int(bottom_y[b, 0, cx].item()) - 14
        cm = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 10.0**2
        clutter_mask[b] = cm
        c[b] = torch.where(cm, torch.tensor(2200.0, device=device), c[b])
        rho[b] = torch.where(cm, torch.tensor(1900.0, device=device), rho[b])

        # 4. Near-surface prop-wash / aeration micro-bubbles
        if bubbles:
            n_bub = int(torch.randint(2, 7, (1,), device=device, generator=gen))
            for _ in range(n_bub):
                bx = int(torch.randint(n_pml + 20, w - n_pml - 20, (1,), device=device, generator=gen))
                by = int(torch.randint(n_pml + 16, n_pml + 44, (1,), device=device, generator=gen))
                bm = ((yy - by) ** 2 + (xx - bx) ** 2) <= 1.3**2
                c[b] = torch.where(bm, c_w[b] * 0.88, c[b])
                rho[b] = torch.where(bm, torch.tensor(880.0, device=device), rho[b])

        # 5. 0..K fish (with optional close proximity to clutter)
        k_fish = int(torch.randint(n_fish_range[0], n_fish_range[1] + 1, (1,), device=device, generator=gen))
        fish_counts[b] = k_fish
        for k in range(k_fish):
            fx = int(torch.randint(n_pml + 36, w - n_pml - 36, (1,), device=device, generator=gen))
            max_fy = max(n_pml + 62, int(bottom_y[b, 0, fx].item()) - 16)
            fy = int(torch.randint(n_pml + 50, max_fy, (1,), device=device, generator=gen))
            fish_xy[b, k, 0], fish_xy[b, k, 1] = fy, fx
            fm = ((yy - fy) ** 2 + (xx - fx) ** 2) <= 2.2**2
            fish_mask[b] |= fm
            c[b] = torch.where(fm, c_w[b] * (1.0 - fish_contrast_scale), c[b])
            rho[b] = torch.where(fm, torch.tensor(1000.0 * (1.0 - fish_contrast_scale), device=device), rho[b])

    return {
        "c": c,
        "rho": rho,
        "fish_xy": fish_xy,
        "fish_counts": fish_counts,
        "clutter_mask": rock_mask | clutter_mask,
        "boulder_mask": clutter_mask,
        "fish_mask": fish_mask,
        "t_surf": t_surf,
    }


class HardRealismAFE(nn.Module):
    """
    Full analog/hardware realism stack:
    - 2.5D -> 3D spherical spreading correction (extra 1/t^alpha attenuation)
    - T/R blanking dead-zone + exponential LNA recovery tail
    - Per-channel gain (+/- dB) & fractional-sample delay/phase mismatch
    - Piezo bandpass, TGC, thermal noise, PWM trolling-motor RFI spikes
    - Hard analog clipping & STE-differentiable N-bit ADC quantization
    """

    def __init__(
        self,
        dt: float,
        f_center: float = 125e3,
        frac_bw: float = 0.65,
        adc_bits: int = 14,
        v_ref: float = 0.06,
        noise_std: float = 1.5e-5,
        tgc_gain: float = 18.0,
        tgc_exp: float = 1.6,
        blank_steps: int = 160,
        spread_exp: float = 0.85, # 0.5 matches 3D flat bottom; 1.0 matches 3D point fish
        pwm_rfi_prob: float = 0.35, # Probability a ping gets brushed/PWM motor impulse noise
        gain_jitter_db: float = 1.5,
        delay_jitter_samples: float = 0.6,
    ):
        super().__init__()
        self.dt = dt
        self.adc_bits = adc_bits
        self.v_ref = v_ref
        self.noise_std = noise_std
        self.tgc_gain = tgc_gain
        self.tgc_exp = tgc_exp
        self.blank_steps = blank_steps
        self.spread_exp = spread_exp
        self.pwm_rfi_prob = pwm_rfi_prob
        self.gain_jitter_db = gain_jitter_db
        self.delay_jitter_samples = delay_jitter_samples

        n_taps = 65
        t = (torch.arange(n_taps, dtype=torch.float32) - n_taps // 2) * dt
        sigma = 0.4 / (f_center * frac_bw)
        kern = torch.exp(-0.5 * (t / sigma) ** 2) * torch.cos(2.0 * math.pi * f_center * t)
        self.register_buffer("bp_kern", (kern / (kern.abs().sum() + 1e-12)).view(1, 1, -1))

    def forward(self, rx: torch.Tensor, apply_jitter: bool = True) -> tuple[torch.Tensor, float]:
        B, C, T = rx.shape
        device = rx.device

        # 1. 2.5D spherical spreading penalty (2D FDTD decays too slowly vs real 3D lakes)
        idx = torch.arange(T, device=device, dtype=rx.dtype)
        t_ref = max(float(self.blank_steps), 1.0)
        spread = (t_ref / idx.clamp(min=t_ref)) ** self.spread_exp
        y = rx * spread[None, None, :]

        # 2. Hardware T/R switch blanking + exponential LNA overload recovery
        blank_mask = (idx >= self.blank_steps).float()
        lna_tail = 0.002 * torch.exp(-(idx - self.blank_steps).clamp(min=0.0) / 14.0) * blank_mask
        y = y * blank_mask[None, None, :] + lna_tail[None, None, :]

        # 3. Per-channel gain & fractional delay skew (analog front-end & cable mismatch)
        if apply_jitter and (self.gain_jitter_db > 0 or self.delay_jitter_samples > 0):
            g_db = (torch.rand((B, C, 1), device=device) * 2.0 - 1.0) * self.gain_jitter_db
            y = y * (10.0 ** (g_db / 20.0))
            if self.delay_jitter_samples > 0:
                d_samp = (torch.rand((B, C, 1), device=device) * 2.0 - 1.0) * self.delay_jitter_samples
                freqs = torch.fft.rfftfreq(T, d=1.0, device=device)[None, None, :]
                phase = torch.exp(-2j * math.pi * freqs * d_samp)
                y = torch.fft.irfft(torch.fft.rfft(y, dim=-1) * phase, n=T, dim=-1)

        # 4. Piezo bandpass + TGC ramp
        k = self.bp_kern.expand(C, 1, -1)
        y = F.conv1d(y, k, padding=k.shape[-1] // 2, groups=C)
        tau = torch.linspace(0.0, 1.0, T, device=device, dtype=rx.dtype)[None, None, :]
        y = y * (1.0 + self.tgc_gain * (tau**self.tgc_exp))

        # 5. Thermal noise + periodic trolling-motor PWM impulse RFI
        y = y + self.noise_std * torch.randn_like(y)
        if self.pwm_rfi_prob > 0:
            has_rfi = torch.rand(B, device=device) < self.pwm_rfi_prob
            if has_rfi.any():
                # ~20 kHz PWM switching spikes shared across channels via common battery ground
                period = max(int(round((1.0 / 20e3) / self.dt)), 12)
                offset = int(torch.randint(0, period, (1,), device=device))
                rfi = torch.zeros((B, 1, T), device=device, dtype=rx.dtype)
                rfi[has_rfi, :, offset::period] = 1.0
                rfi = rfi * (self.noise_std * 25.0) * (torch.randn_like(rfi).sign())
                y = y + rfi

        # 6. Hard rail saturation + STE N-bit quantization
        clipped_frac = (y.abs() >= self.v_ref).float().mean().item()
        y_clip = torch.clamp(y, -self.v_ref, self.v_ref)
        if self.adc_bits is not None and self.adc_bits < 32:
            q_step = (2.0 * self.v_ref) / (2**self.adc_bits - 1)
            y_q = torch.round(y_clip / q_step) * q_step
            y_out = y_clip + (y_q - y_clip).detach()
        else:
            y_out = y_clip

        return y_out, clipped_frac
