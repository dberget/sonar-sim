# exp_blind_nulling.py
import math
import time
import torch
import torch.nn as nn
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from realism import HardRealismAFE, build_hard_lake_batch


def _eval_illumination_db(sim, c, rho, tx_wave, coords, fish_mask, clutter_mask) -> float:
    with torch.no_grad():
        _, energy = sim.forward(c, rho, tx_wave, coords, coords, use_checkpoint=False, record_energy=True)
        e_fish = energy[fish_mask].mean().item() + 1e-18
        e_clut = energy[clutter_mask].mean().item() + 1e-18
        return 10.0 * math.log10(e_fish / e_clut)


@torch.no_grad()
def dort_blind_null_waveform(
    sim: AcousticFDTD2D,
    afe: HardRealismAFE,
    c: torch.Tensor, # (1, H, W)
    rho: torch.Tensor, # (1, H, W)
    coords: torch.Tensor, # (4, 2)
    base_pulse: torch.Tensor, # (T,)
    tx_active_len: int = 160,
    n_null_modes: int = 1,
) -> tuple[torch.Tensor, float]:
    """
    Zero-oracle DORT clutter nuller:
    1. Measures 4x4 multistatic echo matrix K(t) using 4 probe pings.
    2. Computes per-frequency SVD of K(w).
    3. Projects nominal CHIRP into orthogonal complement of top-k clutter singular vectors.
    """
    N = coords.shape[0]
    T = base_pulse.shape[0]
    device = c.device

    # Capture 4x4 multistatic matrix in a single GPU batch of size N
    tx_probe = torch.zeros((N, N, T), device=device)
    for i in range(N):
        tx_probe[i, i] = base_pulse
    rx_raw = sim.forward(c.expand(N, -1, -1), rho.expand(N, -1, -1), tx_probe, coords, coords, use_checkpoint=False)
    rx_dig, _ = afe(rx_raw, apply_jitter=False) # (N_tx, N_rx, T)

    t0 = time.perf_counter()
    # K_mat[f, rx, tx]
    K_f = torch.fft.rfft(rx_dig, dim=-1).permute(2, 1, 0) # (F, N, N)
    _, _, Vh = torch.linalg.svd(K_f)

    # Shift nominal pulse into center of active TX window to preserve causality after phase projection
    shift = tx_active_len // 4
    p_shift = torch.roll(base_pulse, shifts=shift)
    W_nom = torch.fft.rfft(p_shift, dim=-1)[:, None, None].expand(-1, N, 1) # (F, N, 1)

    V_clut_H = Vh[:, :n_null_modes, :] # (F, k, N)
    proj = V_clut_H.mH @ (V_clut_H @ W_nom) # Component hitting boulder/bottom
    W_null = (W_nom - proj).squeeze(-1).T # (N, F)

    tx_null = torch.fft.irfft(W_null, n=T, dim=-1)
    # Causal Tukey-like window to active DAC window + strict power normalization
    win = torch.zeros(T, device=device)
    win[:tx_active_len] = torch.hann_window(tx_active_len, device=device).sqrt()
    tx_null = tx_null * win[None, :]
    ref_rms = base_pulse[:tx_active_len].pow(2).mean().sqrt()
    tx_null = tx_null / (tx_null[:, :tx_active_len].pow(2).mean().sqrt() + 1e-8) * ref_rms
    compute_ms = (time.perf_counter() - t0) * 1e3

    return tx_null[None, :, :], compute_ms


class BlindNullPolicyNet(nn.Module):
    """<1 ms neural policy: maps 4-ch raw Ping-1 echo -> 4-ch clutter-nulling Ping-2 TX waveform."""

    def __init__(self, n_ch: int = 4, tx_active_len: int = 160):
        super().__init__()
        self.n_ch = n_ch
        self.tx_active_len = tx_active_len
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, 32, kernel_size=15, stride=2, padding=7),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(20),
            nn.Flatten(),
            nn.Linear(64 * 20, 256),
            nn.GELU(),
            nn.Linear(256, n_ch * tx_active_len),
        )

    def forward(self, rx_probe: torch.Tensor, ref_rms: torch.Tensor) -> torch.Tensor:
        x = torch.sign(rx_probe) * torch.log1p(torch.abs(rx_probe) * 2e3)
        raw = self.enc(x).view(rx_probe.shape[0], self.n_ch, self.tx_active_len)
        win = torch.hann_window(self.tx_active_len, device=rx_probe.device).sqrt()[None, None, :]
        raw = raw * win
        rms = raw.pow(2).mean(dim=(1, 2), keepdim=True).sqrt() + 1e-8
        return raw / rms * ref_rms


def run_blind_nulling_benchmark(train_steps: int = 150):
    device = get_device()
    sim = AcousticFDTD2D(h=256, w=256, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 2300
    tx_active_len = 160
    afe = HardRealismAFE(dt=sim.dt, adc_bits=14, blank_steps=150, pwm_rfi_prob=0.25, f_center=60e3).to(device)
    coords = torch.tensor([[32.0, 119.0], [32.0, 125.0], [32.0, 131.0], [32.0, 137.0]], device=device)

    base_pulse = ricker_or_chirp(n_steps, sim.dt, f0=45e3, f1=75e3, pulse_dur=34e-6, device=device)
    ref_rms = base_pulse[:tx_active_len].pow(2).mean().sqrt()
    tx_base_1 = base_pulse[None, None, :].repeat(1, 4, 1)

    # 1. Train blind neural policy across randomized boulder/rock scenes
    policy = BlindNullPolicyNet(4, tx_active_len).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)

    B = 4
    for step in range(1, train_steps + 1):
        batch = build_hard_lake_batch(B, 256, 256, n_fish_range=(1, 1), fish_contrast_scale=0.05, device=device)
        with torch.no_grad():
            rx1 = sim.forward(batch["c"], batch["rho"], tx_base_1.expand(B, -1, -1), coords, coords, use_checkpoint=False)
            rx1_dig, _ = afe(rx1, apply_jitter=True)

        tx2_act = policy(rx1_dig, ref_rms)
        tx2_full = torch.cat([tx2_act, torch.zeros((B, 4, n_steps - tx_active_len), device=device)], dim=-1)
        _, energy = sim.forward(
            batch["c"], batch["rho"], tx2_full, coords, coords,
            chunk_size=50, use_checkpoint=True, record_energy=True,
        )

        # Blind training objective: minimize boulder/bottom energy while preserving mid-water energy
        water_roi = (~batch["clutter_mask"]) & (torch.arange(256, device=device)[None, :, None] > 65)
        e_clut = (energy * batch["boulder_mask"].float()).sum(dim=(1, 2)) / (batch["boulder_mask"].float().sum(dim=(1, 2)) + 1.0)
        e_water = (energy * water_roi.float()).sum(dim=(1, 2)) / (water_roi.float().sum(dim=(1, 2)) + 1.0)
        smooth = (tx2_act[:, :, 1:] - tx2_act[:, :, :-1]).pow(2).mean()
        loss = (torch.log(e_clut + 1e-12) - torch.log(e_water + 1e-12)).mean() + 0.05 * smooth

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

    # 2. Held-out unseen evaluation: Baseline vs. DORT vs. Blind Neural Policy
    policy.eval()
    gains_dort, gains_net = [], []
    for seed in range(1001, 1017):
        val = build_hard_lake_batch(1, 256, 256, n_fish_range=(1, 1), fish_contrast_scale=0.05, device=device, seed=seed)
        r_base = _eval_illumination_db(sim, val["c"], val["rho"], tx_base_1, coords, val["fish_mask"], val["boulder_mask"])

        tx_dort, dort_ms = dort_blind_null_waveform(sim, afe, val["c"], val["rho"], coords, base_pulse, tx_active_len, n_null_modes=1)
        r_dort = _eval_illumination_db(sim, val["c"], val["rho"], tx_dort, coords, val["fish_mask"], val["boulder_mask"])

        with torch.no_grad():
            rx1 = sim.forward(val["c"], val["rho"], tx_base_1, coords, coords, use_checkpoint=False)
            rx1_dig, _ = afe(rx1, apply_jitter=False)
            t0 = time.perf_counter()
            tx2_act = policy(rx1_dig, ref_rms)
            net_ms = (time.perf_counter() - t0) * 1e3
            tx2 = torch.cat([tx2_act, torch.zeros((1, 4, n_steps - tx_active_len), device=device)], dim=-1)
        r_net = _eval_illumination_db(sim, val["c"], val["rho"], tx2, coords, val["fish_mask"], val["boulder_mask"])

        gains_dort.append(r_dort - r_base)
        gains_net.append(r_net - r_base)

    print(f"[Blind Nulling] DORT SVD Mean Gain: {sum(gains_dort)/len(gains_dort):+.2f} dB ({dort_ms:.2f} ms)")
    print(f"[Blind Nulling] PolicyNet Mean Gain: {sum(gains_net)/len(gains_net):+.2f} dB ({net_ms:.2f} ms)")
    print("per scene DORT", [round(v,1) for v in gains_dort]); print("per scene policy", [round(v,1) for v in gains_net])
    return {"dort_gain_db": sum(gains_dort) / len(gains_dort), "policy_gain_db": sum(gains_net) / len(gains_net)}


if __name__ == "__main__":
    run_blind_nulling_benchmark()
