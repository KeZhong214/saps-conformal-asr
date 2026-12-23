"""Exact zero-truncation rank-space PyTorch CUDA conformal solver for large vocabularies.

Operates directly on pre-sorted (N, K) float64 logits/probabilities (descending by
logit with exact stable ascending token-ID tie-breaking), avoiding materializing dense
unsorted (N, K) arrays in CPU RAM. Supports all 9 Round 05 methods with exact parity
to the dense NumPy implementations in `scores.py`, `predictor.py`, and `advanced_methods.py`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.conformal.predictor import (
    _fast_escv_nonempty,
    conformal_quantile,
    exact_quantile_index,
    sample_uniforms,
)
from src.evaluation.metrics import (
    DEFAULT_SSCV_BINS,
    expected_calibration_error,
    negative_log_likelihood,
)


def _select_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.device(device)
    if d.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return d


def reconstruct_sorted_logits_f64(
    sorted_logits_fp16: np.ndarray,
    sorted_logits_top2048_fp32: np.ndarray | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Reconstruct full (N, K) float64 sorted logits tensor with FP32 top-2048 precision."""
    dev = _select_device(device)
    # Allocate in float64 on target device, overwriting top-2048 slice in float32->float64
    out = torch.as_tensor(sorted_logits_fp16, device=dev, dtype=torch.float64)
    if sorted_logits_top2048_fp32 is not None:
        top_m = int(sorted_logits_top2048_fp32.shape[1])
        out[:, :top_m] = torch.as_tensor(
            sorted_logits_top2048_fp32, device=dev, dtype=torch.float64
        )
    return out


def compute_rank_probs_and_summary(
    sorted_logits: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 250,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Compute float64 p1 and normalized entropy H_norm across full K without OOM.

    Returns:
        p1: (N,) float64 tensor on sorted_logits.device
        h_norm: (N,) float64 tensor on sorted_logits.device
        p1_np: (N,) float64 NumPy array
        h_norm_np: (N,) float64 NumPy array
    """
    n, k = sorted_logits.shape
    dev = sorted_logits.device
    inv_t = 1.0 / float(temperature)
    inv_log_k = 1.0 / float(np.log(float(k))) if k > 1 else 0.0

    p1 = torch.empty(n, dtype=torch.float64, device=dev)
    h_norm = torch.zeros(n, dtype=torch.float64, device=dev)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        z = sorted_logits[start:end] * inv_t
        probs = torch.softmax(z, dim=-1)
        p1[start:end] = probs[:, 0]
        if k > 1:
            p_clip = torch.clamp(probs, min=1e-12, max=1.0)
            ent = -torch.sum(probs * torch.log(p_clip), dim=1)
            h_norm[start:end] = torch.clamp(ent * inv_log_k, 0.0, 1.0)
    return p1, h_norm, p1.cpu().numpy(), h_norm.cpu().numpy()


def _eval_lac_scores_sizes(
    sorted_logits: torch.Tensor,
    true_rank0: torch.Tensor,
    temperature: float = 1.0,
    q_hat: float | None = None,
    chunk_size: int = 250,
) -> tuple[np.ndarray, np.ndarray | None]:
    n, _ = sorted_logits.shape
    inv_t = 1.0 / float(temperature)
    true_scores = np.empty(n, dtype=np.float64)
    sizes = np.empty(n, dtype=np.int64) if q_hat is not None else None
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        probs = torch.softmax(sorted_logits[start:end] * inv_t, dim=-1)
        s = 1.0 - probs
        rows = torch.arange(end - start, device=sorted_logits.device)
        true_scores[start:end] = s[rows, true_rank0[start:end]].cpu().numpy()
        if sizes is not None:
            sizes[start:end] = torch.sum(s <= q_hat, dim=1).cpu().numpy()
    return true_scores, sizes


def _eval_aps_raps_scores_sizes(
    sorted_logits: torch.Tensor,
    true_rank0: torch.Tensor,
    u: torch.Tensor,
    lam: float = 0.0,
    k_reg: int = 1,
    temperature: float = 1.0,
    q_hat: float | None = None,
    chunk_size: int = 250,
) -> tuple[np.ndarray, np.ndarray | None]:
    n, k = sorted_logits.shape
    dev = sorted_logits.device
    inv_t = 1.0 / float(temperature)
    penalty = None
    if lam > 0.0:
        ranks_1 = torch.arange(1, k + 1, dtype=torch.float64, device=dev)
        penalty = float(lam) * (ranks_1 > float(k_reg)).to(torch.float64)

    true_scores = np.empty(n, dtype=np.float64)
    sizes = np.empty(n, dtype=np.int64) if q_hat is not None else None
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        probs = torch.softmax(sorted_logits[start:end] * inv_t, dim=-1)
        aug = probs if penalty is None else (probs + penalty[None, :])
        cs = torch.cumsum(aug, dim=1)
        pref = cs - aug
        sc = pref + u[start:end, None] * aug
        rows = torch.arange(end - start, device=dev)
        true_scores[start:end] = sc[rows, true_rank0[start:end]].cpu().numpy()
        if sizes is not None:
            sizes[start:end] = torch.sum(sc <= q_hat, dim=1).cpu().numpy()
    return true_scores, sizes


def _eval_saps_family_scores_sizes(
    sorted_logits: torch.Tensor,
    true_rank0: torch.Tensor,
    u: torch.Tensor,
    lam: float,
    kappa: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    r_ref: float = 0.05,
    h_mean: float = 0.0,
    h_std: float = 1.0,
    temperature: float = 1.0,
    q_hat: float | None = None,
    tau: float = 0.005,
    chunk_size: int = 250,
    p1_pre: torch.Tensor | None = None,
    h_norm_pre: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact rank-space scores and sizes for SAPS, MEA-SAPS, RC-SAPS, RC-MEA-SAPS."""
    n, k = sorted_logits.shape
    dev = sorted_logits.device
    inv_t = 1.0 / float(temperature)
    use_bg = (float(beta) != 0.0) or (float(gamma) != 0.0)

    # Fast exact path when beta == 0 (no need to scan K-dim probabilities for w_tail!)
    if float(beta) == 0.0:
        if p1_pre is None or (float(gamma) != 0.0 and h_norm_pre is None):
            p1, h_norm, _, _ = compute_rank_probs_and_summary(
                sorted_logits, temperature=temperature, chunk_size=chunk_size
            )
        else:
            p1, h_norm = p1_pre, h_norm_pre

        if float(gamma) == 0.0:
            phi = torch.ones(n, dtype=torch.float64, device=dev)
        else:
            z_h = torch.clamp((float(h_mean) - h_norm) / (float(h_std) + 1e-6), -3.0, 3.0)
            phi = torch.exp(float(gamma) * z_h)

        if float(kappa) == 0.0:
            psi = torch.ones(n, dtype=torch.float64, device=dev)
        else:
            r1 = torch.clamp(1.0 - p1, 0.0, 1.0)
            psi = torch.clamp(((float(r_ref) + float(tau)) / (r1 + float(tau))) ** float(kappa), 0.25, 8.0)

        scale = float(lam) * psi * phi
        tr_f = true_rank0.to(torch.float64)
        ts = torch.where(true_rank0 == 0, u * p1, p1 + (tr_f - 1.0 + u) * scale)
        true_scores = ts.cpu().numpy()

        sizes = None
        if q_hat is not None:
            qh = float(q_hat)
            top1_in = (u * p1) <= qh
            if k <= 1:
                sz = top1_in.to(torch.int64)
            elif np.isinf(qh) and qh > 0:
                sz = torch.full((n,), k, dtype=torch.int64, device=dev)
            else:
                # Closed-form count of r >= 1 with p1 + (r - 1 + u) * scale <= qh,
                # verified on the exact boundary index to eliminate any float rounding!
                sz = torch.zeros(n, dtype=torch.int64, device=dev)
                pos_s = scale > 0.0
                if torch.any(pos_s):
                    est = torch.floor((qh - p1[pos_s]) / scale[pos_s] + 1.0 - u[pos_s]).to(torch.int64)
                    est = torch.clamp(est, min=0, max=k - 1)
                    # Check est and est+1 exact inequality against qh
                    can_inc = est < (k - 1)
                    idx_inc = torch.where(can_inc, est + 1, est)
                    sc_inc = p1[pos_s] + (idx_inc.to(torch.float64) - 1.0 + u[pos_s]) * scale[pos_s]
                    est = torch.where(can_inc & (sc_inc <= qh), est + 1, est)
                    can_dec = est >= 1
                    sc_est = p1[pos_s] + (est.to(torch.float64) - 1.0 + u[pos_s]) * scale[pos_s]
                    est = torch.where(can_dec & (sc_est > qh), est - 1, est)
                    sz[pos_s] = est
                if torch.any(~pos_s):
                    sz[~pos_s] = torch.where(p1[~pos_s] <= qh, k - 1, 0)
                sz = sz + top1_in.to(torch.int64)
            sizes = sz.cpu().numpy()
        return true_scores, sizes

    # General exact path with beta > 0 (chunked full K on CUDA)
    true_scores = np.empty(n, dtype=np.float64)
    sizes = np.empty(n, dtype=np.int64) if q_hat is not None else None
    inv_log_k = 1.0 / float(np.log(float(k))) if k > 1 else 0.0
    b = float(beta)
    g = float(gamma)
    kp = float(kappa)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        probs = torch.softmax(sorted_logits[start:end] * inv_t, dim=-1)
        p1 = probs[:, 0]
        if g == 0.0:
            phi = torch.ones(end - start, dtype=torch.float64, device=dev)
        else:
            p_clip = torch.clamp(probs, min=1e-12, max=1.0)
            hn = torch.clamp(-torch.sum(probs * torch.log(p_clip), dim=1) * inv_log_k, 0.0, 1.0)
            z_h = torch.clamp((float(h_mean) - hn) / (float(h_std) + 1e-6), -3.0, 3.0)
            phi = torch.exp(g * z_h)
        if kp == 0.0:
            psi = torch.ones(end - start, dtype=torch.float64, device=dev)
        else:
            r1 = torch.clamp(1.0 - p1, 0.0, 1.0)
            psi = torch.clamp(((float(r_ref) + float(tau)) / (r1 + float(tau))) ** kp, 0.25, 8.0)

        scale = float(lam) * psi * phi
        u_c = u[start:end]
        tr_c = true_rank0[start:end]
        top1_sc = u_c * p1

        if k > 1:
            delta_tail = (p1[:, None] - probs[:, 1:]) / (p1[:, None] + 1e-12)
            w_tail = (1.0 - b) + b * delta_tail
            w_cs = torch.cumsum(w_tail, dim=1)
            tail_sc = p1[:, None] + scale[:, None] * ((w_cs - w_tail) + u_c[:, None] * w_tail)
            rows = torch.arange(end - start, device=dev)
            nz = tr_c > 0
            ts_c = top1_sc.clone()
            if torch.any(nz):
                ts_c[nz] = tail_sc[rows[nz], tr_c[nz] - 1]
            true_scores[start:end] = ts_c.cpu().numpy()
            if sizes is not None:
                qh = float(q_hat)
                sz_c = (top1_sc <= qh).to(torch.int64) + torch.sum(tail_sc <= qh, dim=1)
                sizes[start:end] = sz_c.cpu().numpy()
        else:
            true_scores[start:end] = top1_sc.cpu().numpy()
            if sizes is not None:
                sizes[start:end] = (top1_sc <= float(q_hat)).to(torch.int64).cpu().numpy()
    return true_scores, sizes


def _make_inner_splits(seed: int, n_tune: int, n_inner_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_half = n_tune // 2
    splits = []
    for s_idx in range(n_inner_splits):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 999, int(s_idx)]))
        perm = rng.permutation(n_tune)
        splits.append((perm[:n_half], perm[n_half:]))
    return splits


def evaluate_metrics_from_rank_outputs(
    sizes: np.ndarray,
    covered: np.ndarray,
    raw_p1: np.ndarray,
    alpha: float,
    min_stratum_size: int = 15,
    vocab_size: int = 51864,
) -> dict[str, float]:
    """Compute all Round 05 metrics strictly using unmodified T=1.0 raw_p1."""
    sz = np.asarray(sizes, dtype=np.int64)
    cov_f = np.asarray(covered, dtype=np.float64)
    p1 = np.asarray(raw_p1, dtype=np.float64)
    n = sz.shape[0]
    target = 1.0 - float(alpha)

    apss = float(np.mean(sz))
    # ESCV (non-empty j >= 1) and weighted variant
    u_sz, cnts = np.unique(sz, return_counts=True)
    escv_max, escv_w_sum, escv_tot, n_valid = 0.0, 0.0, 0, 0
    escv_all = 0.0
    for s_val, c_val in zip(u_sz, cnts):
        if int(c_val) < min_stratum_size:
            continue
        viol = max(0.0, target - float(np.mean(cov_f[sz == s_val])))
        if viol > escv_all:
            escv_all = viol
        if int(s_val) == 0:
            continue
        if viol > escv_max:
            escv_max = viol
        escv_w_sum += float(c_val) * viol
        escv_tot += int(c_val)
        n_valid += 1
    escv_w = escv_w_sum / escv_tot if escv_tot > 0 else 0.0

    # SSCV (expand last bin upper bound to vocab_size for K=51,864)
    sscv_val = 0.0
    bins = list(DEFAULT_SSCV_BINS)
    max_s = int(np.max(sz)) if n > 0 else 0
    if bins and max_s > bins[-1][1]:
        bins[-1] = (bins[-1][0], max_s)
    for lo, hi in bins:
        mask = (sz >= lo) & (sz <= hi)
        if int(np.sum(mask)) < min_stratum_size:
            continue
        v = max(0.0, target - float(np.mean(cov_f[mask])))
        if v > sscv_val:
            sscv_val = v

    # WCCG_conf strictly on unmodified raw_p1 deciles
    order = np.argsort(p1, kind="mergesort")
    groups = np.array_split(order, 10)
    wccg_conf = 0.0
    for grp in groups:
        if grp.size < min_stratum_size:
            continue
        v = max(0.0, target - float(np.mean(cov_f[grp])))
        if v > wccg_conf:
            wccg_conf = v

    # High-confidence diagnostics strictly on raw_p1 > 0.99 and > 0.90
    hc99 = p1 > 0.99
    if np.any(hc99):
        hc_sing = float(np.mean(sz[hc99] == 1))
        hc_ge2 = float(np.mean(sz[hc99] >= 2))
        hc_emp = float(np.mean(sz[hc99] == 0))
        assert abs(hc_sing + hc_ge2 + hc_emp - 1.0) < 1e-12, "High-conf >0.99 partition error"
    else:
        hc_sing, hc_ge2 = float("nan"), float("nan")

    hc90 = p1 > 0.90
    hc90_sing = float(np.mean(sz[hc90] == 1)) if np.any(hc90) else float("nan")

    return {
        "coverage": float(np.mean(cov_f)),
        "apss": apss,
        "vocab_pruning_pct": float(100.0 * (1.0 - apss / float(vocab_size))),
        "median_size": float(np.median(sz)),
        "p90_size": float(np.quantile(sz, 0.90)),
        "empty_rate": float(np.mean(sz == 0)),
        "escv": float(escv_max),
        "escv_weighted": float(escv_w),
        "escv_num_strata": float(n_valid),
        "escv_including_empty": float(escv_all),
        "sscv": float(sscv_val),
        "wccg_conf": float(wccg_conf),
        "singleton_rate": float(np.mean(sz == 1)),
        "highconf_singleton_rate": hc_sing,
        "highconf_forced_ge2": hc_ge2,
        "highconf90_singleton_rate": hc90_sing,
    }


def _tune_raps_rank(
    z_tune: torch.Tensor,
    tr_tune: torch.Tensor,
    u_tune: torch.Tensor,
    alpha: float,
    seed: int,
    k_reg_grid: list[int],
    lam_grid: list[float],
    n_inner_splits: int,
    chunk_size: int = 250,
) -> dict[str, Any]:
    n_tune = z_tune.shape[0]
    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)
    best_apss = float("inf")
    best_p = {"k_reg": int(k_reg_grid[0]), "lam": float(lam_grid[0])}
    for kr in k_reg_grid:
        for lv in lam_grid:
            ts_all, _ = _eval_aps_raps_scores_sizes(
                z_tune, tr_tune, u_tune, lam=float(lv), k_reg=int(kr), chunk_size=chunk_size
            )
            apss_sum = 0.0
            for ic, iv in inner_splits:
                qh = conformal_quantile(ts_all[ic], alpha)
                iv_t = torch.as_tensor(iv, device=z_tune.device, dtype=torch.long)
                _, sz_iv = _eval_aps_raps_scores_sizes(
                    z_tune[iv_t], tr_tune[iv_t], u_tune[iv_t],
                    lam=float(lv), k_reg=int(kr), q_hat=qh, chunk_size=chunk_size,
                )
                apss_sum += float(np.mean(sz_iv))
            m_apss = apss_sum / float(n_inner_splits)
            if m_apss < best_apss - 1e-12:
                best_apss = m_apss
                best_p = {"k_reg": int(kr), "lam": float(lv)}
    return best_p


def _exact_count_le_sorted_tail(
    base_tail: torch.Tensor,
    p1: torch.Tensor,
    scale: torch.Tensor,
    q_hat: float,
) -> torch.Tensor:
    """Exact count of r in [0, K-2] satisfying p1[i] + scale[i] * base_tail[i, r] <= q_hat.

    Uses O(log K) searchsorted on monotonic non-decreasing base_tail followed by exact
    boundary inequality checks so results match dense comparison bit-for-bit.
    """
    m, k_m1 = base_tail.shape
    dev = base_tail.device
    if k_m1 == 0:
        return torch.zeros(m, dtype=torch.int64, device=dev)
    if np.isinf(q_hat) and q_hat > 0:
        return torch.full((m,), k_m1, dtype=torch.int64, device=dev)

    qh = float(q_hat)
    counts = torch.zeros(m, dtype=torch.int64, device=dev)
    pos = scale > 0.0
    if torch.any(pos):
        bt = base_tail[pos]
        p1_p = p1[pos]
        sc_p = scale[pos]
        thr = (qh - p1_p) / sc_p
        # searchsorted(right=True) returns count of elements <= thr
        est = torch.searchsorted(bt, thr[:, None].contiguous(), right=True).squeeze(1)
        est = torch.clamp(est, 0, k_m1)
        rows = torch.arange(bt.shape[0], device=dev)
        # Verify exact un-divided inequality at boundary (handles 1-ULP rounding)
        for _ in range(2):
            can_inc = est < k_m1
            idx_i = torch.where(can_inc, est, torch.clamp(est - 1, min=0))
            val_i = p1_p + sc_p * bt[rows, idx_i]
            est = torch.where(can_inc & (val_i <= qh), est + 1, est)
            can_dec = est > 0
            idx_d = torch.where(can_dec, est - 1, torch.zeros_like(est))
            val_d = p1_p + sc_p * bt[rows, idx_d]
            est = torch.where(can_dec & (val_d > qh), est - 1, est)
        counts[pos] = est
    if torch.any(~pos):
        counts[~pos] = torch.where(p1[~pos] <= qh, k_m1, 0)
    return counts


def _precompute_base_tail_gpu(
    z_tune: torch.Tensor,
    tr_tune: torch.Tensor,
    u_tune: torch.Tensor,
    beta: float,
    temperature: float = 1.0,
    chunk_size: int = 250,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute monotonic (N_tune, K-1) base_tail and (N_tune,) true_base ONCE per beta."""
    n, k = z_tune.shape
    dev = z_tune.device
    if k <= 1:
        return torch.zeros((n, 0), dtype=torch.float64, device=dev), torch.zeros(n, dtype=torch.float64, device=dev)
    b = float(beta)
    if b == 0.0:
        r_idx = torch.arange(0, k - 1, dtype=torch.float64, device=dev)[None, :]
        base_tail = r_idx + u_tune[:, None]
        tr_f = tr_tune.to(torch.float64)
        true_base = torch.where(tr_tune == 0, torch.zeros_like(tr_f), tr_f - 1.0 + u_tune)
        return base_tail, true_base

    inv_t = 1.0 / float(temperature)
    base_tail = torch.empty((n, k - 1), dtype=torch.float64, device=dev)
    true_base = torch.zeros(n, dtype=torch.float64, device=dev)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        probs = torch.softmax(z_tune[start:end] * inv_t, dim=-1)
        p1 = probs[:, 0]
        delta = (p1[:, None] - probs[:, 1:]) / (p1[:, None] + 1e-12)
        w = (1.0 - b) + b * delta
        w_cs = torch.cumsum(w, dim=1)
        bt = (w_cs - w) + u_tune[start:end, None] * w
        base_tail[start:end] = bt
        tr_c = tr_tune[start:end]
        nz = tr_c > 0
        if torch.any(nz):
            rows = torch.arange(end - start, device=dev)
            true_base[start:end][nz] = bt[rows[nz], tr_c[nz] - 1]
    return base_tail, true_base


def _tune_saps_rc_mea_rank(
    z_tune: torch.Tensor,
    tr_tune: torch.Tensor,
    u_tune: torch.Tensor,
    alpha: float,
    seed: int,
    lam_grid: list[float],
    kappa_grid: list[float],
    beta_grid: list[float],
    gamma_grid: list[float],
    eta: float,
    n_inner_splits: int,
    min_stratum_size: int = 15,
    temperature: float = 1.0,
    staged: bool = True,
    chunk_size: int = 250,
) -> tuple[dict[str, float], float, tuple[float, float]]:
    """Fast exact zero-leakage rank-space tuner using hoisted base_tail + O(log K) searchsorted."""
    n_tune = z_tune.shape[0]
    n_half = n_tune // 2
    target = 1.0 - float(alpha)
    inner_min_stratum = max(10, int(round(min_stratum_size * (n_half / 5000.0))))
    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)

    p1_t, hn_t, p1_np, hn_np = compute_rank_probs_and_summary(
        z_tune, temperature=temperature, chunk_size=chunk_size
    )
    r1_t = torch.clamp(1.0 - p1_t, 0.0, 1.0)
    r1_np = r1_t.cpu().numpy()
    u_p1_t = u_tune * p1_t
    is_top1_t = tr_tune == 0
    k_star = exact_quantile_index(n_half, alpha)

    ic_tensors = [torch.as_tensor(ic, device=z_tune.device, dtype=torch.long) for ic, _ in inner_splits]
    iv_tensors = [torch.as_tensor(iv, device=z_tune.device, dtype=torch.long) for _, iv in inner_splits]
    split_h_stats = [
        (float(np.mean(hn_np[ic])), float(np.std(hn_np[ic], ddof=0)))
        for ic, _ in inner_splits
    ]
    split_r_refs = [
        float(max(1e-3, float(np.median(r1_np[ic]))))
        for ic, _ in inner_splits
    ]

    # Precompute phi_ic / phi_iv per gamma, psi_ic / psi_iv per kappa (zero leakage!)
    phi_cache: dict[float, list[torch.Tensor]] = {}
    psi_cache: dict[float, list[torch.Tensor]] = {}

    def get_phis(gv: float) -> list[torch.Tensor]:
        g = float(gv)
        if g not in phi_cache:
            if g == 0.0:
                ones = torch.ones(n_tune, dtype=torch.float64, device=z_tune.device)
                phi_cache[g] = [ones] * n_inner_splits
            else:
                phi_cache[g] = [
                    torch.exp(g * torch.clamp((hm - hn_t) / (hs + 1e-6), -3.0, 3.0))
                    for hm, hs in split_h_stats
                ]
        return phi_cache[g]

    def get_psis(kv: float) -> list[torch.Tensor]:
        kp = float(kv)
        if kp not in psi_cache:
            if kp == 0.0:
                ones = torch.ones(n_tune, dtype=torch.float64, device=z_tune.device)
                psi_cache[kp] = [ones] * n_inner_splits
            else:
                psi_cache[kp] = [
                    torch.clamp(((rr + 0.005) / (r1_t + 0.005)) ** kp, 0.25, 8.0)
                    for rr in split_r_refs
                ]
        return psi_cache[kp]

    def eval_with_base(
        base_tail: torch.Tensor, true_base: torch.Tensor, lv: float, kv: float, gv: float
    ) -> float:
        phis = get_phis(gv)
        psis = get_psis(kv)
        obj_sum = 0.0
        for s_idx, (ic_t, iv_t) in enumerate(zip(ic_tensors, iv_tensors)):
            scale = float(lv) * psis[s_idx] * phis[s_idx]
            ic_sc = torch.where(is_top1_t[ic_t], u_p1_t[ic_t], p1_t[ic_t] + scale[ic_t] * true_base[ic_t])
            if k_star > ic_sc.shape[0]:
                qh = float("inf")
            else:
                qh = float(torch.kthvalue(ic_sc, k_star).values.item())

            top1_in = (u_p1_t[iv_t] <= qh).to(torch.int64)
            tail_in = _exact_count_le_sorted_tail(base_tail[iv_t], p1_t[iv_t], scale[iv_t], qh)
            sz_iv_t = top1_in + tail_in
            val_apss = float(sz_iv_t.to(torch.float64).mean().item())
            if eta > 0.0:
                iv_sc = torch.where(is_top1_t[iv_t], u_p1_t[iv_t], p1_t[iv_t] + scale[iv_t] * true_base[iv_t])
                val_cov = (iv_sc <= qh).to(torch.float64).cpu().numpy()
                sz_iv = sz_iv_t.cpu().numpy()
                val_escv = _fast_escv_nonempty(
                    sz_iv, val_cov, target=target,
                    min_stratum_size=inner_min_stratum, pool_tail_fallback=True,
                )
                obj_sum += val_apss * (1.0 + float(eta) * val_escv)
            else:
                obj_sum += val_apss
        return obj_sum / float(n_inner_splits)

    best_obj = float("inf")
    best_p = {"lam": float(lam_grid[0]), "kappa": float(kappa_grid[0]), "beta": 0.0, "gamma": 0.0}

    # Stage 1: (lam, kappa) with beta=0, gamma=0
    bt0, tb0 = _precompute_base_tail_gpu(z_tune, tr_tune, u_tune, beta=0.0, temperature=temperature, chunk_size=chunk_size)
    for kv in kappa_grid:
        for lv in lam_grid:
            obj = eval_with_base(bt0, tb0, float(lv), float(kv), 0.0)
            if obj < best_obj - 1e-12:
                best_obj = obj
                best_p = {"lam": float(lv), "kappa": float(kv), "beta": 0.0, "gamma": 0.0}

    has_bg = any(float(b) > 0.0 for b in beta_grid) or any(float(g) > 0.0 for g in gamma_grid)
    if has_bg:
        if staged:
            lams_f = [float(x) for x in lam_grid]
            idx_s = lams_f.index(best_p["lam"])
            target_lams = lams_f[max(0, idx_s - 1): min(len(lams_f), idx_s + 2)]
            target_kappas = [best_p["kappa"]]
        else:
            target_lams = [float(x) for x in lam_grid]
            target_kappas = [float(x) for x in kappa_grid]

        # Loop beta outermost so base_tail (207 MB) is computed ONCE per beta!
        for bv in beta_grid:
            b = float(bv)
            if b == 0.0:
                bt, tb = bt0, tb0
            else:
                bt, tb = _precompute_base_tail_gpu(z_tune, tr_tune, u_tune, beta=b, temperature=temperature, chunk_size=chunk_size)
            for kv in target_kappas:
                for lv in target_lams:
                    for gv in gamma_grid:
                        if b == 0.0 and float(gv) == 0.0:
                            continue
                        obj = eval_with_base(bt, tb, lv, kv, float(gv))
                        if obj < best_obj - 1e-12:
                            best_obj = obj
                            best_p = {"lam": lv, "kappa": kv, "beta": b, "gamma": float(gv)}
            if b != 0.0:
                del bt, tb

    del bt0, tb0
    r_ref_tune = float(max(1e-3, float(np.median(r1_np))))
    h_stats_tune = (float(np.mean(hn_np)), float(np.std(hn_np, ddof=0)))
    return best_p, r_ref_tune, h_stats_tune


def _tune_confts_saps_rank(
    z_tune: torch.Tensor,
    tr_tune: torch.Tensor,
    u_tune: torch.Tensor,
    alpha: float,
    seed: int,
    temp_grid: list[float],
    lam_grid: list[float],
    n_inner_splits: int,
    chunk_size: int = 250,
) -> dict[str, float]:
    n_tune = z_tune.shape[0]
    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)
    ic_tensors = [torch.as_tensor(ic, device=z_tune.device, dtype=torch.long) for ic, _ in inner_splits]
    iv_tensors = [torch.as_tensor(iv, device=z_tune.device, dtype=torch.long) for _, iv in inner_splits]
    best_apss = float("inf")
    best_p = {"temperature": 1.0, "lam": float(lam_grid[0])}

    for tv in temp_grid:
        t = float(tv)
        p1_t, _, _, _ = compute_rank_probs_and_summary(z_tune, temperature=t, chunk_size=chunk_size)
        for lv in lam_grid:
            lam = float(lv)
            apss_sum = 0.0
            for ic_t, iv_t in zip(ic_tensors, iv_tensors):
                ts_ic, _ = _eval_saps_family_scores_sizes(
                    z_tune[ic_t], tr_tune[ic_t], u_tune[ic_t], lam=lam, temperature=t,
                    p1_pre=p1_t[ic_t], chunk_size=chunk_size,
                )
                qh = conformal_quantile(ts_ic, alpha)
                _, sz_iv = _eval_saps_family_scores_sizes(
                    z_tune[iv_t], tr_tune[iv_t], u_tune[iv_t], lam=lam, temperature=t,
                    q_hat=qh, p1_pre=p1_t[iv_t], chunk_size=chunk_size,
                )
                apss_sum += float(np.mean(sz_iv))
            m_apss = apss_sum / float(n_inner_splits)
            if m_apss < best_apss - 1e-12:
                best_apss = m_apss
                best_p = {"temperature": t, "lam": lam}
    return best_p


def fit_and_predict_method_rank(
    method: str,
    sorted_logits: torch.Tensor,
    true_rank0: torch.Tensor,
    tune_idx: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float,
    seed: int,
    grids: dict[str, Any],
    pool_size: int,
    n_inner_splits: int = 5,
    min_stratum_size: int = 15,
    chunk_size: int = 250,
    confts_t_override: float | None = None,
    eval_logits: torch.Tensor | None = None,
    eval_true_rank0: torch.Tensor | None = None,
) -> dict[str, Any]:
    """End-to-end zero-leakage tuning, calibration, and prediction for one method & seed."""
    dev = sorted_logits.device
    it = torch.as_tensor(tune_idx, device=dev, dtype=torch.long)
    ic = torch.as_tensor(cal_idx, device=dev, dtype=torch.long)
    ite = torch.as_tensor(test_idx, device=dev, dtype=torch.long)

    z_tune, tr_tune = sorted_logits[it], true_rank0[it]
    z_cal, tr_cal = sorted_logits[ic], true_rank0[ic]
    z_eval_src = sorted_logits if eval_logits is None else eval_logits
    tr_eval_src = true_rank0 if eval_true_rank0 is None else eval_true_rank0
    z_test, tr_test = z_eval_src[ite], tr_eval_src[ite]

    u_tune = torch.as_tensor(sample_uniforms(seed, "tune", tune_idx, pool_size), device=dev, dtype=torch.float64)
    u_cal = torch.as_tensor(sample_uniforms(seed, "cal", cal_idx, pool_size), device=dev, dtype=torch.float64)
    u_test = torch.as_tensor(sample_uniforms(seed, "test", test_idx, pool_size), device=dev, dtype=torch.float64)

    best_temp, best_kappa, best_beta, best_gamma, best_lam = 1.0, 0.0, 0.0, 0.0, float("nan")
    best_k_reg = -1

    if method == "LAC":
        cal_sc, _ = _eval_lac_scores_sizes(z_cal, tr_cal, chunk_size=chunk_size)
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_lac_scores_sizes(z_test, tr_test, q_hat=q_hat, chunk_size=chunk_size)
    elif method == "APS":
        cal_sc, _ = _eval_aps_raps_scores_sizes(z_cal, tr_cal, u_cal, lam=0.0, chunk_size=chunk_size)
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_aps_raps_scores_sizes(z_test, tr_test, u_test, lam=0.0, q_hat=q_hat, chunk_size=chunk_size)
    elif method == "RAPS":
        bp = _tune_raps_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            k_reg_grid=grids["raps_k_reg"], lam_grid=grids["raps_lam"],
            n_inner_splits=n_inner_splits, chunk_size=chunk_size,
        )
        best_lam, best_k_reg = float(bp["lam"]), int(bp["k_reg"])
        cal_sc, _ = _eval_aps_raps_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, k_reg=best_k_reg, chunk_size=chunk_size
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_aps_raps_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, k_reg=best_k_reg, q_hat=q_hat, chunk_size=chunk_size
        )
    elif method == "SAPS":
        bp, rr, hs = _tune_saps_rc_mea_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            lam_grid=grids["lam"], kappa_grid=[0.0], beta_grid=[0.0], gamma_grid=[0.0],
            eta=0.0, n_inner_splits=n_inner_splits, min_stratum_size=min_stratum_size, chunk_size=chunk_size,
        )
        best_lam = bp["lam"]
        cal_sc, _ = _eval_saps_family_scores_sizes(z_cal, tr_cal, u_cal, lam=best_lam, chunk_size=chunk_size)
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(z_test, tr_test, u_test, lam=best_lam, q_hat=q_hat, chunk_size=chunk_size)
    elif method == "MEA-SAPS(eta=0.5)":
        bp, rr, hs = _tune_saps_rc_mea_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            lam_grid=grids["lam"], kappa_grid=[0.0], beta_grid=grids["beta"], gamma_grid=grids["gamma"],
            eta=0.5, n_inner_splits=n_inner_splits, min_stratum_size=min_stratum_size, staged=False, chunk_size=chunk_size,
        )
        best_lam, best_beta, best_gamma = bp["lam"], bp["beta"], bp["gamma"]
        cal_sc, _ = _eval_saps_family_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, beta=best_beta, gamma=best_gamma,
            h_mean=hs[0], h_std=hs[1], chunk_size=chunk_size,
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, beta=best_beta, gamma=best_gamma,
            h_mean=hs[0], h_std=hs[1], q_hat=q_hat, chunk_size=chunk_size,
        )
    elif method == "RC-SAPS":
        bp, rr, hs = _tune_saps_rc_mea_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            lam_grid=grids["lam"], kappa_grid=grids["kappa"], beta_grid=[0.0], gamma_grid=[0.0],
            eta=0.5, n_inner_splits=n_inner_splits, min_stratum_size=min_stratum_size, chunk_size=chunk_size,
        )
        best_lam, best_kappa = bp["lam"], bp["kappa"]
        cal_sc, _ = _eval_saps_family_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, kappa=best_kappa, r_ref=rr, chunk_size=chunk_size,
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, kappa=best_kappa, r_ref=rr, q_hat=q_hat, chunk_size=chunk_size,
        )
    elif method == "RC-MEA-SAPS":
        bp, rr, hs = _tune_saps_rc_mea_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            lam_grid=grids["lam"], kappa_grid=grids["kappa"], beta_grid=grids["beta"], gamma_grid=grids["gamma"],
            eta=0.5, n_inner_splits=n_inner_splits, min_stratum_size=min_stratum_size, staged=True, chunk_size=chunk_size,
        )
        best_lam, best_kappa, best_beta, best_gamma = bp["lam"], bp["kappa"], bp["beta"], bp["gamma"]
        cal_sc, _ = _eval_saps_family_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, kappa=best_kappa, beta=best_beta, gamma=best_gamma,
            r_ref=rr, h_mean=hs[0], h_std=hs[1], chunk_size=chunk_size,
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, kappa=best_kappa, beta=best_beta, gamma=best_gamma,
            r_ref=rr, h_mean=hs[0], h_std=hs[1], q_hat=q_hat, chunk_size=chunk_size,
        )
    elif method == "ConfTS-SAPS":
        bp_ct = _tune_confts_saps_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            temp_grid=grids["confts_temp"], lam_grid=grids["lam"],
            n_inner_splits=n_inner_splits, chunk_size=chunk_size,
        )
        best_temp, best_lam = bp_ct["temperature"], bp_ct["lam"]
        cal_sc, _ = _eval_saps_family_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, temperature=best_temp, chunk_size=chunk_size,
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, temperature=best_temp, q_hat=q_hat, chunk_size=chunk_size,
        )
    elif method == "ConfTS-RC-MEA-SAPS":
        if confts_t_override is None:
            bp_ct = _tune_confts_saps_rank(
                z_tune, tr_tune, u_tune, alpha, seed,
                temp_grid=grids["confts_temp"], lam_grid=grids["lam"],
                n_inner_splits=n_inner_splits, chunk_size=chunk_size,
            )
            best_temp = bp_ct["temperature"]
        else:
            best_temp = float(confts_t_override)
        bp, rr, hs = _tune_saps_rc_mea_rank(
            z_tune, tr_tune, u_tune, alpha, seed,
            lam_grid=grids["lam"], kappa_grid=grids["kappa"], beta_grid=grids["beta"], gamma_grid=grids["gamma"],
            eta=0.5, n_inner_splits=n_inner_splits, min_stratum_size=min_stratum_size,
            temperature=best_temp, staged=True, chunk_size=chunk_size,
        )
        best_lam, best_kappa, best_beta, best_gamma = bp["lam"], bp["kappa"], bp["beta"], bp["gamma"]
        cal_sc, _ = _eval_saps_family_scores_sizes(
            z_cal, tr_cal, u_cal, lam=best_lam, kappa=best_kappa, beta=best_beta, gamma=best_gamma,
            r_ref=rr, h_mean=hs[0], h_std=hs[1], temperature=best_temp, chunk_size=chunk_size,
        )
        q_hat = conformal_quantile(cal_sc, alpha)
        test_sc, sizes = _eval_saps_family_scores_sizes(
            z_test, tr_test, u_test, lam=best_lam, kappa=best_kappa, beta=best_beta, gamma=best_gamma,
            r_ref=rr, h_mean=hs[0], h_std=hs[1], temperature=best_temp, q_hat=q_hat, chunk_size=chunk_size,
        )
    else:
        raise ValueError(f"Unknown large-vocab method: {method!r}")

    covered = test_sc <= q_hat
    return {
        "q_hat": float(q_hat),
        "sizes": sizes,
        "covered": covered,
        "best_lam": float(best_lam),
        "best_k_reg": int(best_k_reg),
        "best_temp": float(best_temp),
        "best_kappa": float(best_kappa),
        "best_beta": float(best_beta),
        "best_gamma": float(best_gamma),
    }


def compute_speech_model_stats(
    sorted_logits: torch.Tensor,
    true_rank0: np.ndarray,
    chunk_size: int = 250,
) -> dict[str, float]:
    """Compute Top-1, Top-5, 15-bin ECE, NLL, mean normalized entropy, and high-conf rates."""
    n, k = sorted_logits.shape
    p1_t, hn_t, p1_np, hn_np = compute_rank_probs_and_summary(
        sorted_logits, temperature=1.0, chunk_size=chunk_size
    )
    tr = np.asarray(true_rank0, dtype=np.int64)
    correct = (tr == 0).astype(np.float64)
    top1 = float(np.mean(correct))
    top5 = float(np.mean(tr < 5))

    # 15-bin ECE directly from (p1_np, correct)
    edges = np.linspace(0.0, 1.0, 16)
    ece_val = 0.0
    for b in range(15):
        lo, hi = edges[b], edges[b + 1]
        mask = (p1_np >= lo) & (p1_np <= hi) if b == 0 else (p1_np > lo) & (p1_np <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece_val += (cnt / n) * abs(float(np.mean(correct[mask])) - float(np.mean(p1_np[mask])))

    # Exact NLL from full-K float64 softmax
    nll_sum = 0.0
    dev = sorted_logits.device
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        lsm = torch.log_softmax(sorted_logits[start:end], dim=-1)
        rows = torch.arange(end - start, device=dev)
        tr_c = torch.as_tensor(tr[start:end], device=dev, dtype=torch.long)
        nll_sum += float(-torch.sum(lsm[rows, tr_c]).cpu().item())

    return {
        "n_utterances": int(n),
        "vocab_size": int(k),
        "top1_acc": top1,
        "top5_acc": top5,
        "ece": float(ece_val),
        "nll": float(nll_sum / n),
        "mean_norm_entropy": float(np.mean(hn_np)),
        "pct_p1_gt_99": float(100.0 * np.mean(p1_np > 0.99)),
        "pct_p1_gt_90": float(100.0 * np.mean(p1_np > 0.90)),
    }
