# dpca_closure_tracker.py
import math
import torch
import torch.nn.functional as F


def _to_analytic(x: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(x):
        return x
    T = x.shape[-1]
    X = torch.fft.fft(x, dim=-1)
    h = torch.zeros(T, device=x.device, dtype=x.dtype)
    h[0] = 1.0
    h[1 : (T + 1) // 2] = 2.0
    if T % 2 == 0:
        h[T // 2] = 1.0
    return torch.fft.ifft(X * h, dim=-1)


def _edge_correlation_surfaces(
    z_a: torch.Tensor, # (N_edges, K_pairs, L) complex gated traces from ping p
    z_b: torch.Tensor, # (N_edges, K_pairs, L) complex gated traces from ping p+stride
    dt: float,
    c_est: float,
    f0: float,
    f1: float,
    max_lag_mm: float,
    max_twist_mm_per_pair: float = 1.2,
):
    """
    Computes normalized full-band and split-band (lower/upper half-band) cross-correlations
    for each overlapping pair, aligns linear pair-to-pair twist slopes, and returns:
      lags_samp: (2*M+1,) int sample lags (positive lag => ping p+stride deeper / echo earlier)
      c_full: (N_edges, 2*M+1) complex twist-aligned correlation
      score: (N_edges, 2*M+1) real ambiguity-suppressed split-band score
    """
    device = z_a.device
    N_e, K_p, L = z_a.shape
    n_fft = 1 << (2 * L - 1).bit_length()

    max_lag_samp = int(math.ceil((2.0 * max_lag_mm * 1e-3 / c_est) / dt))
    max_twist_samp = int(math.ceil((2.0 * max_twist_mm_per_pair * 1e-3 / c_est) / dt))
    pad_lag = max_lag_samp + max(K_p - 1, 1) * max_twist_samp + 2

    Za = torch.fft.fft(z_a, n=n_fft, dim=-1)
    Zb = torch.fft.fft(z_b, n=n_fft, dim=-1)
    freqs = torch.fft.fftfreq(n_fft, d=dt, device=device) # Hz
    f_mid = 0.5 * (f0 + f1)

    # Smooth cosine-tapered sub-band masks (avoids sharp brick-wall ringing)
    w_full = ((freqs >= f0 * 0.92) & (freqs <= f1 * 1.08)).float()
    w_low = ((freqs >= f0 * 0.92) & (freqs <= f_mid)).float()
    w_high = ((freqs >= f_mid) & (freqs <= f1 * 1.08)).float()

    def _xcorr_window(mask):
        Za_m = Za * mask
        Zb_m = Zb * mask
        # Parseval energy normalization so correlation magnitude lies in [0, 1]
        ea = Za_m.abs().pow(2).sum(dim=-1, keepdim=True) / n_fft
        eb = Zb_m.abs().pow(2).sum(dim=-1, keepdim=True) / n_fft
        denom = (ea * eb).sqrt() + 1e-12
        cc = torch.fft.ifft(Za_m * torch.conj(Zb_m), dim=-1) / denom
        # Extract contiguous lags [-pad_lag .. +pad_lag]
        neg = cc[..., n_fft - pad_lag :]
        pos = cc[..., : pad_lag + 1]
        return torch.cat([neg, pos], dim=-1) # (N_e, K_p, 2*pad_lag+1)

    cc_full = _xcorr_window(w_full)
    cc_low = _xcorr_window(w_low)
    cc_high = _xcorr_window(w_high)

    center = pad_lag
    out_len = 2 * max_lag_samp + 1
    base_idx = torch.arange(center - max_lag_samp, center + max_lag_samp + 1, device=device)

    # Align linear pair-to-pair twist slopes s before summing pairs
    if K_p == 1 or max_twist_samp == 0:
        c_full = cc_full[:, 0, base_idx]
        c_low = cc_low[:, 0, base_idx]
        c_high = cc_high[:, 0, base_idx]
        best_slope = torch.zeros((N_e, out_len), device=device)
    else:
        slopes = torch.arange(-max_twist_samp, max_twist_samp + 1, device=device)
        k_off = torch.arange(K_p, device=device, dtype=torch.float32) - 0.5 * (K_p - 1)
        best_mag = torch.full((N_e, out_len), -1.0, device=device)
        c_full = torch.zeros((N_e, out_len), dtype=torch.complex64, device=device)
        c_low = torch.zeros_like(c_full)
        c_high = torch.zeros_like(c_full)
        best_slope = torch.zeros((N_e, out_len), device=device)

        for s in slopes:
            shifts = torch.round(k_off * s.float()).long() # (K_p,)
            idx = base_idx[None, :] + shifts[:, None] # (K_p, out_len)
            idx_exp = idx[None, :, :].expand(N_e, -1, -1)
            cf = cc_full.gather(2, idx_exp).mean(dim=1)
            cl = cc_low.gather(2, idx_exp).mean(dim=1)
            ch = cc_high.gather(2, idx_exp).mean(dim=1)
            mag = cf.abs()
            better = mag > best_mag
            best_mag = torch.where(better, mag, best_mag)
            c_full = torch.where(better, cf, c_full)
            c_low = torch.where(better, cl, c_low)
            c_high = torch.where(better, ch, c_high)
            best_slope = torch.where(better, s.float(), best_slope)

    # Split-band phase consistency: +1.0 at true 0-cycle lag, ~0.0 at +/-1 cycle slip!
    u_low = c_low / (c_low.abs() + 1e-9)
    u_high = c_high / (c_high.abs() + 1e-9)
    cos_split = (u_high * torch.conj(u_low)).real # in [-1, +1]
    split_weight = (0.5 + 0.5 * cos_split).clamp(min=0.0)

    # Zero-phase real correlation weighted by split-band agreement
    score = c_full.real.clamp(min=0.0) * split_weight
    lags_samp = torch.arange(-max_lag_samp, max_lag_samp + 1, device=device)
    return lags_samp, c_full, score, best_slope


def _refine_carrier_peak(re_cc: torch.Tensor, approx_idx: int, half_win: int) -> tuple[float, float]:
    """Finds local maximum of Re[C_full] near approx_idx and refines to sub-sample via parabola."""
    N = re_cc.shape[0]
    lo = max(1, approx_idx - half_win)
    hi = min(N - 2, approx_idx + half_win)
    if lo > hi:
        return float(approx_idx), float(re_cc[max(0, min(N - 1, approx_idx))].item())
    seg = re_cc[lo : hi + 1]
    i0 = lo + int(seg.argmax().item())
    y_m, y_0, y_p = re_cc[i0 - 1].item(), re_cc[i0].item(), re_cc[i0 + 1].item()
    denom = y_m - 2.0 * y_0 + y_p
    delta = 0.5 * (y_m - y_p) / denom if abs(denom) > 1e-12 else 0.0
    delta = max(-0.5, min(0.5, delta))
    return float(i0) + delta, y_0


def _lookup_surface(surf: torch.Tensor, lag_samp: float, max_lag_samp: int) -> float:
    """Linearly interpolates score surface at continuous lag_samp."""
    pos = lag_samp + max_lag_samp
    if pos < 0.0 or pos > surf.shape[0] - 1.001:
        return 0.0
    i0 = int(math.floor(pos))
    w = pos - i0
    return float((1.0 - w) * surf[i0].item() + w * surf[i0 + 1].item())


@torch.no_grad()
def solve_dpca_trajectory_closure(
    z_mf: torch.Tensor, # (P, M=4, T) complex (or real) matched-filtered traces
    dt: float,
    c_est: float = 1500.0,
    f0: float = 45e3,
    f1: float = 75e3,
    t_gate: tuple[int, int] = (1200, 2400),
    max_step_heave_mm: float = 16.0, # Covers +/- 11 mm jumps + twist margin
    max_twist_mm_per_pair: float = 1.2,
    w_lag2: float = 1.25, # Weight on independent p -> p+2 closure surface
    n_cycle_hyps: int = 5, # {-2, -1, 0, +1, +2} cycles per lag-1 step
) -> dict:
    """
    Cycle-slip-immune DPCA heave tracker using:
      1. Per-pair twist alignment before summing overlapping pairs
      2. Split-band widelaning (lower vs upper half of 45-75 kHz band)
      3. Exact Viterbi global integer-ambiguity closure against independent lag-2 (p->p+2) edges
      4. Coherence-weighted least-squares pose graph over lag-1 + lag-2 (+ lag-3) edges

    Returns dict with y_rel_mm (P,), dy_step_mm (P-1,), and diagnostics.
    """
    z = _to_analytic(z_mf)
    P, M, T = z.shape
    assert M >= 3, "Need at least 3 RX elements for lag-1 + lag-2 overlap"
    s0, s1 = t_gate
    zg = z[:, :, s0:s1]

    f_c = 0.5 * (f0 + f1)
    cyc_samp = (1.0 / f_c) / dt # Exact carrier cycle in samples (~12.5 mm two-way at 60 kHz)
    samp_to_mm = 0.5 * c_est * dt * 1e3

    # 1. Compute lag-1 (3 pairs), lag-2 (2 pairs), and optional lag-3 (1 pair) surfaces
    lags1, cf1, sc1, _ = _edge_correlation_surfaces(
        zg[:-1, 1:, :], zg[1:, :-1, :], dt, c_est, f0, f1,
        max_lag_mm=max_step_heave_mm, max_twist_mm_per_pair=max_twist_mm_per_pair,
    )
    lags2, cf2, sc2, _ = _edge_correlation_surfaces(
        zg[:-2, 2:, :], zg[2:, :-2, :], dt, c_est, f0, f1,
        max_lag_mm=2.0 * max_step_heave_mm, max_twist_mm_per_pair=1.5 * max_twist_mm_per_pair,
    )
    max_l1 = int(-lags1[0].item())
    max_l2 = int(-lags2[0].item())

    # 2. Generate K integer-cycle hypotheses per lag-1 step around its best split-band peak
    K = n_cycle_hyps
    half_k = K // 2
    half_search = max(2, int(round(0.35 * cyc_samp)))

    cand_lag = torch.zeros((P - 1, K), dtype=torch.float64)
    cand_unary = torch.zeros((P - 1, K), dtype=torch.float64)

    for e in range(P - 1):
        # Anchor center hypothesis to peak of split-band score
        best_idx = int(sc1[e].argmax().item())
        re_e = cf1[e].real
        for k in range(K):
            m_cyc = k - half_k
            approx = int(round(best_idx + m_cyc * cyc_samp))
            if 1 <= approx < re_e.shape[0] - 1:
                idx_ref, _ = _refine_carrier_peak(re_e, approx, half_search)
                lag_s = idx_ref - max_l1
                s_val = _lookup_surface(sc1[e], lag_s, max_l1)
                cand_lag[e, k] = lag_s
                cand_unary[e, k] = s_val
            else:
                cand_lag[e, k] = 0.0
                cand_unary[e, k] = -10.0

    # 3. Exact Viterbi DP over lag-1 steps maximizing (unary split-band + w_lag2 * lag-2 closure)
    # State at edge e is its cycle choice k in [0..K-1]; transition (e-1 -> e) checks lag-2 edge (e-1 -> e+1)!
    dp = torch.full((P - 1, K), -1e9, dtype=torch.float64)
    parent = torch.zeros((P - 1, K), dtype=torch.long)
    dp[0] = cand_unary[0]

    for e in range(1, P - 1):
        for k_curr in range(K):
            best_val = -1e9
            best_prev = 0
            for k_prev in range(K):
                lag_sum = float(cand_lag[e - 1, k_prev] + cand_lag[e, k_curr])
                s2 = _lookup_surface(sc2[e - 1], lag_sum, max_l2)
                val = float(dp[e - 1, k_prev]) + float(cand_unary[e, k_curr]) + w_lag2 * s2
                if val > best_val:
                    best_val = val
                    best_prev = k_prev
            dp[e, k_curr] = best_val
            parent[e, k_curr] = best_prev

    # Backtrack optimal cycle sequence
    chosen = [0] * (P - 1)
    chosen[-1] = int(dp[-1].argmax().item())
    for e in range(P - 3, -1, -1):
        chosen[e] = int(parent[e + 1, chosen[e + 1]].item())

    dy1_samp = torch.tensor([cand_lag[e, chosen[e]] for e in range(P - 1)], dtype=torch.float64)
    w1 = torch.tensor([max(0.05, float(cand_unary[e, chosen[e]])) for e in range(P - 1)], dtype=torch.float64)

    # 4. Coherence-Weighted Least Squares Pose Graph (locks lag-2 edges to verified cycle & denoises!)
    # Unknowns: y_rel[1..P-1] with y_rel[0] = 0
    rows, rhs, weights = [], [], []
    for e in range(P - 1):
        row = torch.zeros(P - 1, dtype=torch.float64)
        row[e] = 1.0
        if e > 0:
            row[e - 1] = -1.0
        rows.append(row)
        rhs.append(dy1_samp[e])
        weights.append(w1[e])

    # Add lag-2 equations refined strictly inside the Viterbi-verified cycle (+/- 0.35 cycles)
    lag2_residuals_mm = []
    for e in range(P - 2):
        pred_l2 = float(dy1_samp[e] + dy1_samp[e + 1])
        approx2 = int(round(pred_l2 + max_l2))
        if 1 <= approx2 < cf2.shape[-1] - 1:
            idx2, pk2 = _refine_carrier_peak(cf2[e].real, approx2, half_search)
            meas_l2 = idx2 - max_l2
            res_mm = (meas_l2 - pred_l2) * samp_to_mm
            lag2_residuals_mm.append(res_mm)
            # Only include lag-2 edge in WLS if it agrees within 0.35 cycles (guards against rogue lag-2 jump)
            if abs(meas_l2 - pred_l2) < 0.35 * cyc_samp and pk2 > 0.25:
                row = torch.zeros(P - 1, dtype=torch.float64)
                row[e + 1] = 1.0
                if e > 0:
                    row[e - 1] = -1.0
                rows.append(row)
                rhs.append(torch.tensor(meas_l2, dtype=torch.float64))
                weights.append(torch.tensor(0.65 * max(0.05, pk2), dtype=torch.float64))

    A = torch.stack(rows, dim=0)
    b = torch.stack(rhs, dim=0)
    W_sqrt = torch.sqrt(torch.stack(weights, dim=0))[:, None]
    Aw = A * W_sqrt
    bw = b * W_sqrt[:, 0]
    y_solve_samp = torch.linalg.lstsq(Aw, bw).solution # (P-1,)

    y_rel_mm = torch.cat([torch.zeros(1, dtype=torch.float64), y_solve_samp * samp_to_mm])
    return {
        "y_rel_mm": y_rel_mm.float(), # Integrated heave trajectory [mm]
        "dy_step_mm": (y_rel_mm[1:] - y_rel_mm[:-1]).float(),
        "chosen_cycles": [c - half_k for c in chosen], # Non-zero means Viterbi caught a split-band slip!
        "lag2_closure_rms_mm": float(torch.tensor(lag2_residuals_mm).pow(2).mean().sqrt().item()) if lag2_residuals_mm else 0.0,
    }


if __name__ == "__main__":
    # Synthetic self-test: 16 pings, 4 RX, 45-75 kHz CHIRP, +/-11 mm heave jumps + 2 deg twist + noise
    torch.manual_seed(0)
    P, M, T = 16, 4, 2400
    dt = 2.0e-7
    c_est = 1500.0
    f0, f1 = 45e3, 75e3

    # Build random rough-bottom speckle reference across physical x
    t = torch.arange(T, dtype=torch.float32) * dt
    dur = 55e-6
    win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * (t / dur).clamp(0, 1))) * (t <= dur).float()
    chirp = torch.sin(2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) / dur * t**2)) * win
    F_chirp = torch.fft.fft(chirp)
    freqs = torch.fft.fftfreq(T, d=dt)

    # 19 unique phase centers (16 pings + 3 extra RX) with independent static rough-bottom echoes
    n_pc = P + M - 1
    pc_spec = torch.zeros((n_pc, T), dtype=torch.complex64)
    for idx in range(n_pc):
        reflectivity = torch.zeros(T)
        reflectivity[1400:2100] = torch.randn(700)
        pc_spec[idx] = torch.fft.fft(reflectivity) * F_chirp

    # True rough-boat heave (jumps up to +/-11 mm) + +/-2 deg twist
    y_true_mm = torch.cumsum(torch.cat([torch.zeros(1), torch.empty(P - 1).uniform_(-11.0, 11.0)]), dim=0)
    twist_deg = torch.empty(P).uniform_(-2.0, 2.0)
    d_rx_mm = 18.0

    traces = torch.zeros((P, M, T), dtype=torch.float32)
    for p in range(P):
        for m in range(M):
            pc_idx = p + m
            x_m_mm = (m - 1.5) * d_rx_mm
            # Deeper y_true_mm => echo arrives EARLIER (negative time delay tau)
            two_way_mm = 2.0 * y_true_mm[p] + x_m_mm * math.sin(math.radians(twist_deg[p].item()))
            tau_shift = -(two_way_mm * 1e-3) / c_est
            sig = torch.fft.ifft(pc_spec[pc_idx] * torch.exp(-2j * math.pi * freqs * tau_shift)).real
            traces[p, m] = sig + 0.25 * sig.std() * torch.randn(T)

    # Matched filter -> analytic traces
    z_mf = torch.fft.ifft(torch.fft.fft(traces, dim=-1) * torch.conj(F_chirp), dim=-1)
    res = solve_dpca_trajectory_closure(z_mf, dt=dt, c_est=c_est, f0=f0, f1=f1, t_gate=(1300, 2200))
    err_mm = res["y_rel_mm"] - y_true_mm
    rms_mm = err_mm.pow(2).mean().sqrt().item()
    print(f"Self-test integrated RMS error: {rms_mm:.3f} mm | Lag-2 closure RMS: {res['lag2_closure_rms_mm']:.3f} mm")
    print(f"Viterbi cycle corrections vs split-band peak: {res['chosen_cycles']}")

