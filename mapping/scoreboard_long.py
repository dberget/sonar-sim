# scoreboard.py
import json
import math
import time
import torch
import torch.nn.functional as F
from engine import AcousticFDTD2D, get_device, ricker_or_chirp
from elastic import ElasticFDTD2D, perturb_cavity_cnc, ringdown_decay_db
from exp_sas import matched_filter_analytic
from models import SonarHeatmapNet
from realism import HardRealismAFE, build_hard_lake_batch


# ---------------- 1. PRE-FLIGHT NUMERICAL SANITY GATES ----------------

def run_preflight_sanity_gates() -> dict:
    device = get_device()
    print("=== Running 5 Pre-Flight Physics Sanity Gates ===")
    report = {}

    # Gate 1: PPW >= 10 at f_max=180 kHz in cold 2 C water (c=1412 m/s) & CFL <= 0.5
    dx = 2.0e-3
    f_max = 180e3
    c_min = 1412.0
    ppw = (c_min / f_max) / dx
    # Note: 2 mm grid at 180 kHz gives PPW ~ 3.9 -> deliberately warns you to cap f_max <= 70 kHz or shrink dx!
    sim = AcousticFDTD2D(h=128, w=128, dx=dx, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    report["ppw_at_180khz"] = round(ppw, 2)
    report["safe_fmax_khz_for_10ppw"] = round((c_min / (10.0 * dx)) / 1e3, 1)
    print(f"[Gate 1] PPW check: 10-PPW clean dispersion cap at dx={dx*1e3:.1f}mm is {report['safe_fmax_khz_for_10ppw']} kHz "
          f"(shrink dx to 0.8mm for full 180 kHz accuracy)")

    # Gate 2 (replaced): same ping in a tank too big for any reflection to get back; the difference is the reflection
    T = 450
    pulse = ricker_or_chirp(T, sim.dt, f0=60e3, device=device)
    T2 = 900; p2 = ricker_or_chirp(T2, sim.dt, f0=60e3, device=device)[None, None]
    big = AcousticFDTD2D(h=384, w=384, dx=dx, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    run = lambda s_, n_, o: s_.forward(torch.full((1, n_, n_), 1500.0, device=device), torch.full((1, n_, n_), 1000.0, device=device), p2, torch.tensor([[o, o]], device=device), torch.tensor([[o, o + 18.0]], device=device), use_checkpoint=False)[0, 0]
    with torch.no_grad():
        small_, big_ = run(sim, 128, 64.0), run(big, 384, 192.0)
    pml_db = 20 * math.log10((small_ - big_).abs().max().item() / big_.abs().max().item())
    report["pml_reflection_db"] = round(pml_db, 2)
    print(f"[Gate 2] sponge reflection vs a big tank: {pml_db:.1f} dB")

    # Gate 3: Acoustic Reciprocity G(A->B) == G(B->A) in heterogeneous medium
    batch = build_hard_lake_batch(1, 192, 192, n_pml=24, n_fish_range=(1, 1), device=device, seed=12)
    A = torch.tensor([[40.0, 50.0]], device=device)
    B_pt = torch.tensor([[72.0, 84.0]], device=device)
    sim = AcousticFDTD2D(h=192, w=192, dx=dx, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    with torch.no_grad():
        rx_ab = sim.forward(batch["c"], batch["rho"], pulse[None, None, :], A, B_pt, use_checkpoint=False)
        rx_ba = sim.forward(batch["c"], batch["rho"], pulse[None, None, :], B_pt, A, use_checkpoint=False)
        KK = batch['rho'] * batch['c'] ** 2  # a pressure ping is a volume source times local stiffness: undo it
        rx_ab_, rx_ba = rx_ab * KK[0, 40, 50], rx_ba * KK[0, 72, 84]
        recip_err = ((rx_ab_ - rx_ba).norm() / (rx_ab_.norm() + 1e-30)).item()
    report["reciprocity_rel_err"] = recip_err
    assert recip_err < 1e-3, f"Reciprocity broken: {recip_err:.2e}"
    print(f"[Gate 3] Reciprocity rel error: {recip_err:.2e} (PASS)")

    # Gate 4: Fluid FDTD == Elastic P-SV FDTD when c_s = 0 everywhere
    esim = ElasticFDTD2D(h=192, w=192, dx=dx, c_p_max=2800.0, cfl=0.45, n_pml=24, device=device)
    with torch.no_grad():
        rx_el = esim.forward(batch["c"], torch.zeros_like(batch["c"]), batch["rho"], pulse[None, None, :], A, B_pt)
        fe_err = ((rx_ab - rx_el).norm() / (rx_ab.norm() + 1e-12)).item()
    report["fluid_vs_elastic_zero_cs_err"] = fe_err
    assert fe_err < 1e-3, f"Elastic solver diverges from fluid solver at c_s=0: {fe_err:.2e}"
    print(f"[Gate 4] Fluid vs Elastic (c_s=0) rel err: {fe_err:.2e} (PASS)")

    # Gate 5: Checkpointed Autograd vs Central Finite-Difference Gradient Check
    tiny = AcousticFDTD2D(h=48, w=48, dx=dx, c_max=2000.0, cfl=0.45, n_pml=10, device=device)
    p_tiny = ricker_or_chirp(80, tiny.dt, f0=60e3, device=device)
    c_leaf = torch.full((1, 48, 48), 1500.0, device=device, requires_grad=True)
    r_leaf = torch.full((1, 48, 48), 1000.0, device=device)
    t_pt = torch.tensor([[16.0, 24.0]], device=device)
    r_pt = torch.tensor([[28.0, 24.0]], device=device)
    out = tiny.forward(c_leaf, r_leaf, p_tiny[None, None, :], t_pt, r_pt, chunk_size=20, use_checkpoint=True)
    loss = out.pow(2).sum()
    loss.backward()
    g_auto = c_leaf.grad[0, 22, 24].item()
    eps = 0.5
    with torch.no_grad():
        c_p = c_leaf.detach().clone(); c_p[0, 22, 24] += eps
        c_m = c_leaf.detach().clone(); c_m[0, 22, 24] -= eps
        l_p = tiny.forward(c_p, r_leaf, p_tiny[None, None, :], t_pt, r_pt, use_checkpoint=False).pow(2).sum().item()
        l_m = tiny.forward(c_m, r_leaf, p_tiny[None, None, :], t_pt, r_pt, use_checkpoint=False).pow(2).sum().item()
        g_fd = (l_p - l_m) / (2.0 * eps)
    grad_rel = abs(g_auto - g_fd) / (abs(g_fd) + 1e-9)
    report["autograd_fd_rel_err"] = grad_rel
    assert grad_rel < 2e-2, f"Autograd mismatch: auto={g_auto:.4e} vs fd={g_fd:.4e}"
    print(f"[Gate 5] Checkpointed autograd vs FD rel err: {grad_rel:.2e} (PASS)\n")
    return report


# ---------------- 2. CLASSICAL 4-CH MATCHED-FILTER DAS BASELINE ----------------

@torch.no_grad()
def classical_das_heatmap(
    rx: torch.Tensor, # (B, N_rx, T)
    pulse: torch.Tensor, # (T,)
    tx_coord: torch.Tensor, # (2,) [y, x]
    rx_coords: torch.Tensor, # (N_rx, 2)
    roi: tuple[int, int, int, int],
    dx: float,
    dt: float,
    c_est: float,
    out_h: int = 64,
    out_w: int = 64,
) -> torch.Tensor:
    """Honest classical opponent: Matched Filter + Multistatic Delay-and-Sum beamforming."""
    B, N_rx, T = rx.shape
    device = rx.device
    y0, y1, x0, x1 = roi

    gy, gx = torch.meshgrid(
        torch.linspace(y0, y1, out_h, device=device),
        torch.linspace(x0, x1, out_w, device=device),
        indexing="ij",
    )
    d_tx = torch.sqrt((gy - tx_coord[0]) ** 2 + (gx - tx_coord[1]) ** 2 + 1e-6) # (Gh, Gw)
    d_rx = torch.sqrt(
        (gy[None] - rx_coords[:, 0, None, None]) ** 2 + (gx[None] - rx_coords[:, 1, None, None]) ** 2 + 1e-6
    ) # (N_rx, Gh, Gw)

    sample_idx = ((d_tx[None] + d_rx) * dx / c_est) / dt
    norm_t = 2.0 * (sample_idx / (T - 1)) - 1.0
    grid = torch.stack([norm_t, torch.zeros_like(norm_t)], dim=-1) # (N_rx, Gh, Gw, 2)

    out_maps = []
    for b in range(B):
        z = matched_filter_analytic(rx[b], pulse) # (N_rx, T) complex
        z_in = torch.stack([z.real, z.imag], dim=1)[:, :, None, :]
        samp = F.grid_sample(z_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        beam = samp.sum(dim=0) # (2, Gh, Gw)
        out_maps.append(torch.sqrt(beam[0] ** 2 + beam[1] ** 2 + 1e-12))
    return torch.stack(out_maps, dim=0)[:, None, :, :] # (B, 1, Gh, Gw)


# ---------------- 3. SCOREBOARD METRICS & HARDWARE LATENCY ----------------

def evaluate_pd_at_fixed_far(
    empty_scores: torch.Tensor, # (N_neg,) max score on 0-fish clutter scenes
    fish_scores: torch.Tensor, # (N_pos,) peak score near true fish
    target_far: float = 0.05,
) -> dict:
    thresh = torch.quantile(empty_scores.float(), 1.0 - target_far).item()
    pd = (fish_scores >= thresh).float().mean().item()
    actual_far = (empty_scores >= thresh).float().mean().item()
    return {"threshold": thresh, "pd_at_far": pd, "actual_far": actual_far}


@torch.no_grad()
def benchmark_edge_latency(model: torch.nn.Module, sample_input: torch.Tensor, iters: int = 100) -> dict:
    device = sample_input.device
    model.eval()
    results = {}
    for mode, use_fp16 in [("fp32", False), ("fp16", True)]:
        if use_fp16 and device.type == "cpu":
            continue
        x = sample_input.half() if use_fp16 else sample_input.float()
        m = model.half() if use_fp16 else model.float()
        for _ in range(10):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / iters
        results[f"latency_{mode}_ms"] = round(ms, 3)
        results[f"max_hz_{mode}"] = round(1000.0 / max(ms, 1e-6), 1)
    model.float()
    return results


@torch.no_grad()
def verify_brass_cavity_elastic_and_cnc(binary_cavity: torch.Tensor, y0=31, y1=49, x0=104, x1=152) -> dict:
    """Checks fluid-vs-elastic shear mismatch, late ringdown inside brass, and +/- 1 px CNC erosion."""
    device = get_device()
    H, W = 256, 256
    esim = ElasticFDTD2D(h=H, w=W, dx=2.0e-3, c_p_max=4400.0, cfl=0.45, n_pml=24, device=device)
    n_steps = 600
    pulse = ricker_or_chirp(n_steps, esim.dt, f0=60e3, f1=120e3, pulse_dur=45e-6, device=device)
    tx_c = torch.tensor([[28, 128]], device=device)
    rx_c = torch.tensor([[28, 112], [28, 122], [28, 134], [28, 144]], device=device)

    def _run_mask(m_bin, include_shear: bool):
        c_p = torch.full((1, H, W), 1500.0, device=device)
        c_s = torch.zeros((1, H, W), device=device)
        rho = torch.full((1, H, W), 1000.0, device=device)
        c_p[:, y0:y1, x0:x1] = 1500.0 + m_bin * (4400.0 - 1500.0)
        rho[:, y0:y1, x0:x1] = 1000.0 + m_bin * (8500.0 - 1000.0)
        if include_shear:
            c_s[:, y0:y1, x0:x1] = m_bin * 2100.0
        return esim.forward(c_p, c_s, rho, pulse[None, None, :], tx_c, rx_c, cavity_bbox=(y0, y1, x0, x1))

    rx_fluid, _ = _run_mask(binary_cavity, include_shear=False)
    rx_elast, cav_e = _run_mask(binary_cavity, include_shear=True)
    rx_erode, _ = _run_mask(perturb_cavity_cnc(binary_cavity, mode="erode"), include_shear=True)

    shear_drift = ((rx_elast[:, :, 200:] - rx_fluid[:, :, 200:]).norm() / (rx_fluid[:, :, 200:].norm() + 1e-12)).item()
    cnc_drift = ((rx_erode[:, :, 200:] - rx_elast[:, :, 200:]).norm() / (rx_elast[:, :, 200:].norm() + 1e-12)).item()
    ring_db = ringdown_decay_db(cav_e, early_end=160, late_start=240)

    print(f"[Brass Audit] Shear drift vs fluid sim: {shear_drift*100:.1f}% | CNC 1-cell erode drift: {cnc_drift*100:.1f}% | Late ringdown: {ring_db:.1f} dB")
    return {"shear_drift": shear_drift, "cnc_drift": cnc_drift, "ringdown_db": ring_db}


def main():
    device = get_device()
    ledger = {"device": str(device), "sanity": run_preflight_sanity_gates()}

    # Evaluate Classical 4-Ch DAS on mixed negative-control + OOD temperature scenes
    sim = AcousticFDTD2D(h=256, w=256, dx=2.0e-3, c_max=2800.0, cfl=0.45, n_pml=24, device=device)
    afe = HardRealismAFE(dt=sim.dt, adc_bits=14, blank_steps=160).to(device)
    n_steps = 2300
    pulse = ricker_or_chirp(n_steps, sim.dt, f0=45e3, f1=75e3, pulse_dur=55e-6, device=device) # Clean <= 10 PPW band
    tx_c = torch.tensor([[32.0, 128.0]], device=device)
    rx_c = torch.tensor([[32.0, 113.0], [32.0, 123.0], [32.0, 133.0], [32.0, 143.0]], device=device)
    roi = (65, 165, 50, 206)

    def _score_das(temp_range, n_fish, n_samples=16, seed=500):
        batch = build_hard_lake_batch(n_samples, 256, 256, temp_range=temp_range, n_fish_range=(n_fish, n_fish), device=device, seed=seed)
        with torch.no_grad():
            rx = sim.forward(batch["c"], batch["rho"], pulse[None, None, :].repeat(n_samples, 1, 1), tx_c, rx_c, use_checkpoint=False)
            rx_dig, _ = afe(rx, apply_jitter=True)
            hmap = classical_das_heatmap(rx_dig, pulse, tx_c[0], rx_c, roi, sim.dx, sim.dt, c_est=1480.0)
        return hmap.amax(dim=(1, 2, 3))

    empty_s = _score_das((10.0, 20.0), n_fish=0, n_samples=16, seed=501)
    in_dist_s = _score_das((10.0, 20.0), n_fish=1, n_samples=16, seed=502)
    ood_cold_s = _score_das((2.0, 4.0), n_fish=1, n_samples=16, seed=503)

    ledger["das_baseline_in_dist"] = evaluate_pd_at_fixed_far(empty_s, in_dist_s, target_far=0.05)
    ledger["das_baseline_ood_2c"] = evaluate_pd_at_fixed_far(empty_s, ood_cold_s, target_far=0.05)
    print(f"[Classical 4-ch DAS] Pd @ 5% FAR -> In-Dist: {ledger['das_baseline_in_dist']['pd_at_far']*100:.1f}% | "
          f"OOD 2 C: {ledger['das_baseline_ood_2c']['pd_at_far']*100:.1f}%")

    # Audit a dummy slotted brass mask to verify elastic/CNC pipeline works end-to-end
    dummy_mask = torch.zeros((1, 18, 48), device=device)
    dummy_mask[:, 4:14, 6:42] = 1.0
    dummy_mask[:, 4:14, 14:18] = 0.0
    dummy_mask[:, 4:14, 28:32] = 0.0
    ledger["brass_audit_demo"] = verify_brass_cavity_elastic_and_cnc(dummy_mask)

    # Edge latency check for SonarHeatmapNet
    net = SonarHeatmapNet(n_rx=4, out_h=64, out_w=64).to(device)
    ledger["decoder_latency"] = benchmark_edge_latency(net, torch.randn(1, 4, n_steps, device=device))
    print(f"[Edge Latency] SonarHeatmapNet: {ledger['decoder_latency']}")

    with open("sonar_lab_results.json", "w") as f:
        json.dump(ledger, f, indent=2)
    print("Saved benchmark ledger -> sonar_lab_results.json")


if __name__ == "__main__":
    main()
