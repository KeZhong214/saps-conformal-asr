"""Exact finite-sample split conformal predictor, disjoint splitting, and inner tuning."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING
from typing import Any

import numpy as np

from src.conformal.scores import (
    build_prediction_sets,
    compute_mea_saps_modulator,
    compute_sorted_scores,
    compute_true_label_scores,
    fit_entropy_stats,
    normalized_entropy_per_sample,
    sort_probs_descending,
    unsort_scores,
)

_SPLIT_CODES: dict[str, int] = {
    "tune": 101,
    "cal": 202,
    "test": 303,
    "inner_cal": 404,
    "inner_val": 505,
    "extra": 606,
}


def exact_quantile_index(n_cal: int, alpha: float) -> int:
    """Compute exact 1-based finite-sample conformal quantile index ceil((n_cal + 1)(1 - alpha)).

    Uses Decimal arithmetic to prevent IEEE-754 floating-point overshoot on exact products
    such as (99 + 1) * (1 - 0.14) == 86.0.
    """
    if n_cal < 0:
        raise ValueError(f"n_cal must be non-negative, got {n_cal}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    d_n = Decimal(n_cal)
    d_alpha = Decimal(str(alpha))
    val = (d_n + Decimal(1)) * (Decimal(1) - d_alpha)
    return int(val.to_integral_value(rounding=ROUND_CEILING))


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Compute exact order-statistic quantile q_hat = S_(k*) with k* = ceil((n_cal+1)(1-alpha))."""
    scores = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    n_cal = scores.shape[0]
    if n_cal == 0:
        return float("inf")
    k_star = exact_quantile_index(n_cal, alpha)
    if k_star > n_cal:
        return float("inf")
    if k_star <= 0:
        return float("-inf")
    return float(np.sort(scores)[k_star - 1])


def sample_uniforms(
    seed: int,
    split_name: str,
    sample_indices: np.ndarray,
    pool_size: int | None = None,
) -> np.ndarray:
    """Generate deterministic U[0, 1] variables keyed by (seed, split_name, sample_idx)."""
    idx = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    if split_name not in _SPLIT_CODES:
        raise ValueError(f"Unknown split_name {split_name!r}; expected one of {list(_SPLIT_CODES)}")
    code = _SPLIT_CODES[split_name]
    max_idx = int(np.max(idx))
    total = max(max_idx + 1, int(pool_size) if pool_size is not None else 0)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), code]))
    u_pool = rng.random(total, dtype=np.float64)
    return u_pool[idx]


def make_disjoint_split(
    n_total: int,
    seed: int,
    n_tune: int = 1000,
    n_cal: int = 4000,
    n_test: int = 5000,
) -> dict[str, np.ndarray]:
    """Partition [0, n_total) into strictly pairwise disjoint (tune, cal, test) index arrays."""
    if n_tune + n_cal + n_test > n_total:
        raise ValueError(
            f"Requested split sizes ({n_tune}+{n_cal}+{n_test}={n_tune+n_cal+n_test}) "
            f"exceed n_total={n_total}"
        )
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    perm = rng.permutation(n_total)
    tune_idx = perm[:n_tune]
    cal_idx = perm[n_tune : n_tune + n_cal]
    test_idx = perm[n_tune + n_cal : n_tune + n_cal + n_test]
    return {"tune": tune_idx, "cal": cal_idx, "test": test_idx}


def verify_splits_disjoint(
    splits_by_seed: dict[int, dict[str, np.ndarray]],
    expected_sizes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify strict pairwise disjointness across tune, cal, and test for every seed."""
    per_seed: dict[str, dict[str, Any]] = {}
    all_ok = True
    for seed, sp in sorted(splits_by_seed.items()):
        s_tune = set(int(i) for i in sp["tune"])
        s_cal = set(int(i) for i in sp["cal"])
        s_test = set(int(i) for i in sp["test"])
        ov_tc = len(s_tune & s_cal)
        ov_tt = len(s_tune & s_test)
        ov_ct = len(s_cal & s_test)
        sizes = {"tune": len(sp["tune"]), "cal": len(sp["cal"]), "test": len(sp["test"])}
        unique_ok = (
            len(s_tune) == sizes["tune"]
            and len(s_cal) == sizes["cal"]
            and len(s_test) == sizes["test"]
        )
        size_ok = True
        if expected_sizes is not None:
            size_ok = all(sizes[k] == expected_sizes[k] for k in ("tune", "cal", "test"))
        disjoint = (ov_tc == 0) and (ov_tt == 0) and (ov_ct == 0) and unique_ok and size_ok
        if not disjoint:
            all_ok = False
        per_seed[str(seed)] = {
            "sizes": sizes,
            "overlap_tune_cal": ov_tc,
            "overlap_tune_test": ov_tt,
            "overlap_cal_test": ov_ct,
            "all_indices_unique": unique_ok,
            "size_matches_expected": size_ok,
            "pairwise_disjoint": disjoint,
        }
    return {
        "n_seeds": len(splits_by_seed),
        "expected_sizes": expected_sizes,
        "all_splits_pairwise_disjoint": all_ok,
        "per_seed": per_seed,
    }


def tune_hyperparams_inner(
    probs_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    method: str,
    alpha: float,
    seed: int,
    param_grid: list[dict[str, Any]],
    n_inner_splits: int = 5,
    pool_size: int = 10000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Tune conformal hyperparameters strictly inside D_tune via repeated 50/50 splits.

    Selects the parameter tuple minimizing average validation APSS across `n_inner_splits`.
    Never touches D_cal or D_test.
    """
    m = method.upper()
    if m == "LAC" or m == "APS" or not param_grid:
        return {}, []

    n_tune = probs_tune.shape[0]
    n_half = n_tune // 2
    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)

    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for s_idx in range(n_inner_splits):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 999, int(s_idx)]))
        perm = rng.permutation(n_tune)
        inner_splits.append((perm[:n_half], perm[n_half:]))

    y_tune = np.asarray(labels_tune, dtype=np.int64)
    rows_all = np.arange(n_tune)

    best_params: dict[str, Any] = param_grid[0]
    best_apss = float("inf")
    history: list[dict[str, Any]] = []

    for params in param_grid:
        lam = float(params.get("lam", 0.01))
        k_reg = int(params.get("k_reg", 1))
        sorted_scores, sorted_order = compute_sorted_scores(
            probs=probs_tune, method=m, u=u_tune, lam=lam, k_reg=k_reg
        )
        score_mat = unsort_scores(sorted_scores, sorted_order)
        true_scores = score_mat[rows_all, y_tune]

        apss_list = []
        for ic_idx, iv_idx in inner_splits:
            q_hat = conformal_quantile(true_scores[ic_idx], alpha=alpha)
            val_sizes = np.sum(sorted_scores[iv_idx] <= q_hat, axis=1)
            apss_list.append(float(np.mean(val_sizes)))

        mean_apss = float(np.mean(apss_list))
        rec = {**params, "inner_val_apss_mean": mean_apss}
        history.append(rec)
        if mean_apss < best_apss - 1e-12:
            best_apss = mean_apss
            best_params = dict(params)

    return best_params, history


def _fast_escv_nonempty(
    sizes: np.ndarray,
    covered: np.ndarray,
    target: float,
    min_stratum_size: int = 30,
    pool_tail_fallback: bool = False,
) -> float:
    """Fast vectorized exact-size conditional coverage violation for j >= 1.

    When `pool_tail_fallback=True` (used strictly inside inner tuning validation
    halves `iv_idx`), if fewer than 2 non-empty exact-size strata meet
    `min_stratum_size`, falls back to including the pooled multi-label tail
    {|C(x)| >= 2} when its count >= `min_stratum_size`.
    """
    if sizes.size == 0:
        return 0.0
    max_sz = int(sizes.max())
    if max_sz < 1:
        return 0.0
    counts = np.bincount(sizes, minlength=max_sz + 1)
    cov_sums = np.bincount(sizes, weights=covered, minlength=max_sz + 1)
    valid = counts[1:] >= min_stratum_size
    n_valid = int(np.sum(valid))

    max_v = 0.0
    if n_valid > 0:
        covs = cov_sums[1:][valid] / counts[1:][valid]
        v = float(np.max(target - covs))
        if v > max_v:
            max_v = v

    if pool_tail_fallback and n_valid < 2 and max_sz >= 2:
        tail_cnt = int(np.sum(counts[2:]))
        if tail_cnt >= min_stratum_size:
            tail_cov = float(np.sum(cov_sums[2:])) / float(tail_cnt)
            tail_v = target - tail_cov
            if tail_v > max_v:
                max_v = tail_v

    return max_v if max_v > 0.0 else 0.0


def tune_mea_saps_inner(
    probs_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    alpha: float,
    seed: int,
    lam_grid: list[float],
    beta_grid: list[float],
    gamma_grid: list[float],
    eta: float = 0.0,
    n_inner_splits: int = 5,
    pool_size: int = 10000,
    min_stratum_size: int = 30,
) -> tuple[dict[str, Any], tuple[float, float]]:
    """Fast vectorized zero-leakage tuning of MEA-SAPS strictly inside D_tune.

    Critical anti-leakage invariant:
      - Inside each inner split (ic_idx, iv_idx), entropy stats (h_mean_ic, h_std_ic)
        are computed STRICTLY on ic_idx (never touching iv_idx).
      - The returned (h_mean_tune, h_std_tune) is computed strictly on D_tune
        for subsequent frozen evaluation on D_cal / D_test.

    Supports objective J_eta = APSS * (1 + eta * ESCV_nonempty).
    """
    n_tune, k = probs_tune.shape
    n_half = n_tune // 2
    target = 1.0 - float(alpha)
    k_star = exact_quantile_index(n_half, alpha)
    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)

    sorted_probs, sorted_order = sort_probs_descending(probs_tune)
    p1 = sorted_probs[:, 0]
    h_norm = normalized_entropy_per_sample(sorted_probs)
    y_tune = np.asarray(labels_tune, dtype=np.int64)

    # Inverse rank (0-based) of true label for each sample in D_tune
    ranks_0based = np.empty_like(sorted_order)
    rows_all = np.arange(n_tune)[:, None]
    ranks_0based[rows_all, sorted_order] = np.arange(k)[None, :]
    true_rank0 = ranks_0based[np.arange(n_tune), y_tune]
    is_top1 = true_rank0 == 0
    u_p1 = u_tune * p1

    delta_tail = (p1[:, None] - sorted_probs[:, 1:]) / (p1[:, None] + 1e-12) if k > 1 else None

    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    split_h_stats: list[tuple[float, float]] = []
    for s_idx in range(n_inner_splits):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 999, int(s_idx)]))
        perm = rng.permutation(n_tune)
        ic_idx = perm[:n_half]
        iv_idx = perm[n_half:]
        inner_splits.append((ic_idx, iv_idx))
        # STRICTLY fit entropy statistics on ic_idx only
        split_h_stats.append((float(np.mean(h_norm[ic_idx])), float(np.std(h_norm[ic_idx], ddof=0))))

    lams = np.asarray(lam_grid, dtype=np.float64)
    # Accumulate objective sums across splits for every (beta, gamma, lam)
    best_obj = float("inf")
    best_params: dict[str, Any] = {
        "lam": float(lam_grid[0]),
        "beta": float(beta_grid[0]),
        "gamma": float(gamma_grid[0]),
    }

    # [B2] Proportional inner validation stratum threshold (external D_test remains min_stratum_size=30)
    inner_min_stratum = max(10, int(round(min_stratum_size * (n_half / 5000.0))))

    for beta in beta_grid:
        b = float(beta)
        if k > 1:
            w_tail = (1.0 - b) + b * delta_tail
            w_cumsum = np.cumsum(w_tail, axis=1)
            w_prefix = w_cumsum - w_tail
            base_tail = w_prefix + u_tune[:, None] * w_tail  # (n_tune, k-1)
            true_base = np.zeros(n_tune, dtype=np.float64)
            nz = ~is_top1
            true_base[nz] = base_tail[np.nonzero(nz)[0], true_rank0[nz] - 1]
        else:
            base_tail = np.zeros((n_tune, 0), dtype=np.float64)
            true_base = np.zeros(n_tune, dtype=np.float64)

        for gamma in gamma_grid:
            g = float(gamma)
            # Precompute per-split phi using ONLY ic_idx entropy statistics
            split_phis = [
                compute_mea_saps_modulator(h_norm, h_mean=hm, h_std=hs, gamma=g)
                for hm, hs in split_h_stats
            ]
            # Evaluate every lam across all inner splits
            for lam in lams:
                lv = float(lam)
                obj_sum = 0.0
                for s_idx, (ic_idx, iv_idx) in enumerate(inner_splits):
                    phi = split_phis[s_idx]
                    # True label scores for ic_idx
                    ic_scores = np.where(
                        is_top1[ic_idx],
                        u_p1[ic_idx],
                        p1[ic_idx] + lv * phi[ic_idx] * true_base[ic_idx],
                    )
                    if k_star > ic_scores.shape[0]:
                        q_hat = float("inf")
                    else:
                        q_hat = float(np.partition(ic_scores, k_star - 1)[k_star - 1])

                    # Validation set sizes on iv_idx (vectorized count of ranks <= q_hat)
                    top1_in = u_p1[iv_idx] <= q_hat
                    if k > 1:
                        tail_in = (p1[iv_idx, None] + (lv * phi[iv_idx])[:, None] * base_tail[iv_idx]) <= q_hat
                        val_sizes = top1_in.astype(np.int64) + np.sum(tail_in, axis=1)
                    else:
                        val_sizes = top1_in.astype(np.int64)
                    val_apss = float(np.mean(val_sizes))

                    if eta > 0.0:
                        iv_scores = np.where(
                            is_top1[iv_idx],
                            u_p1[iv_idx],
                            p1[iv_idx] + lv * phi[iv_idx] * true_base[iv_idx],
                        )
                        val_cov = (iv_scores <= q_hat).astype(np.float64)
                        val_escv = _fast_escv_nonempty(
                            val_sizes,
                            val_cov,
                            target=target,
                            min_stratum_size=inner_min_stratum,
                            pool_tail_fallback=True,
                        )
                        obj_sum += val_apss * (1.0 + float(eta) * val_escv)
                    else:
                        obj_sum += val_apss

                mean_obj = obj_sum / float(n_inner_splits)
                if mean_obj < best_obj - 1e-12:
                    best_obj = mean_obj
                    best_params = {"lam": lv, "beta": b, "gamma": g}

    h_stats_tune = fit_entropy_stats(probs_tune)
    return best_params, h_stats_tune


def fit_and_predict_split(
    probs_cal: np.ndarray,
    labels_cal: np.ndarray,
    cal_indices: np.ndarray,
    probs_test: np.ndarray,
    test_indices: np.ndarray,
    method: str,
    alpha: float,
    seed: int,
    params: dict[str, Any] | None = None,
    pool_size: int = 10000,
    h_stats_tune: tuple[float, float] | None = None,
) -> tuple[float, np.ndarray]:
    """Calibrate q_hat on D_cal and construct boolean prediction sets on D_test."""
    p = params or {}
    lam = float(p.get("lam", 0.01))
    k_reg = int(p.get("k_reg", 1))
    beta = float(p.get("beta", 0.0))
    gamma = float(p.get("gamma", 0.0))
    if h_stats_tune is not None:
        h_mean, h_std = float(h_stats_tune[0]), float(h_stats_tune[1])
    else:
        h_mean, h_std = 0.0, 1.0
    m = method.upper().replace("_", "-")

    u_cal = None if m == "LAC" else sample_uniforms(seed, "cal", cal_indices, pool_size=pool_size)
    u_test = None if m == "LAC" else sample_uniforms(seed, "test", test_indices, pool_size=pool_size)

    cal_scores = compute_true_label_scores(
        probs=probs_cal,
        labels=labels_cal,
        method=m,
        u=u_cal,
        lam=lam,
        k_reg=k_reg,
        beta=beta,
        gamma=gamma,
        h_mean=h_mean,
        h_std=h_std,
    )
    q_hat = conformal_quantile(cal_scores, alpha=alpha)
    pred_sets = build_prediction_sets(
        probs=probs_test,
        q_hat=q_hat,
        method=m,
        u=u_test,
        lam=lam,
        k_reg=k_reg,
        beta=beta,
        gamma=gamma,
        h_mean=h_mean,
        h_std=h_std,
    )
    return q_hat, pred_sets
