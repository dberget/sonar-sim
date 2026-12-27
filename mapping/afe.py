# afe.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RealismAFE(nn.Module):
    """
    Simulates real receiver hardware: piezo bandpass filter, TGC ramp, thermal noise,
    analog rail saturation, and N-bit ADC quantization (STE-differentiable).
    """

    def __init__(
        self,
        dt: float,
        f_center: float = 125e3,
        frac_bw: float = 0.65,
        adc_bits: int = 14,
        v_ref: float = 0.08, # Hard saturation rail (tune so 0 dB rock nears ~70% full-scale)
        noise_std: float = 1.5e-5, # Preamp thermal floor
        tgc_gain: float = 12.0, # Range-spreading compensation multiplier at max time
        tgc_exp: float = 1.5,
    ):
        super().__init__()
        self.adc_bits = adc_bits
        self.v_ref = v_ref
        self.noise_std = noise_std
        self.tgc_gain = tgc_gain
        self.tgc_exp = tgc_exp

        # Gabor-like piezo bandpass FIR kernel (prevents DC/Nyquist exploits)
        n_taps = 65
        t = (torch.arange(n_taps, dtype=torch.float32) - n_taps // 2) * dt
        sigma = 0.4 / (f_center * frac_bw)
        kern = torch.exp(-0.5 * (t / sigma) ** 2) * torch.cos(2.0 * math.pi * f_center * t)
        kern = kern / (kern.abs().sum() + 1e-12)
        self.register_buffer("bp_kern", kern.view(1, 1, -1))

    def forward(self, rx: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Returns (digitized_rx, clipped_fraction)."""
        B, C, T = rx.shape

        # 1. Piezo transducer bandpass response
        k = self.bp_kern.expand(C, 1, -1)
        y = F.conv1d(rx, k, padding=k.shape[-1] // 2, groups=C)

        # 2. Time-Gain Compensation (spreading loss recovery)
        tau = torch.linspace(0.0, 1.0, T, device=rx.device, dtype=rx.dtype)[None, None, :]
        tgc = 1.0 + self.tgc_gain * (tau**self.tgc_exp)
        y = y * tgc

        # 3. Analog preamp thermal noise + rail clipping
        y = y + self.noise_std * torch.randn_like(y)
        clipped_frac = (y.abs() >= self.v_ref).float().mean().item()
        y_clip = torch.clamp(y, -self.v_ref, self.v_ref)

        # 4. N-bit uniform ADC quantization (STE preserves gradients to cavities/TX waveforms)
        if self.adc_bits is not None and self.adc_bits < 32:
            q_step = (2.0 * self.v_ref) / (2**self.adc_bits - 1)
            y_q = torch.round(y_clip / q_step) * q_step
            y_out = y_clip + (y_q - y_clip).detach()
        else:
            y_out = y_clip

        return y_out, clipped_frac
