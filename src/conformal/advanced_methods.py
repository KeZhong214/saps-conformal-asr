"""Round 04 advanced conformal methods with strict zero-leakage inner tuning.

Implements:
- RC-SAPS & RC-MEA-SAPS (residual-confidence anti-collapse gating, staged tuning)
- ConfTS-SAPS (order-preserving conformal temperature scaling, TMLR 2025 inspired)
- Entmax-SAPS (1.5-Entmax sparse simplex projection, AISTATS 2025 inspired)
- Clustered-SAPS (difficulty-clustered Mondrian calibration, NeurIPS 2023/2024 inspired)
- ConfTS-RC-MEA-SAPS (synergistic fusion)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.conformal.predictor import (
    _fast_escv_nonempty,
    conformal_quantile,
    exact_quantile_index,
    sample_uniforms,
    tune_hyperparams_inner,
)
from src.conformal.scores import (
    compute_entmax_saps_sorted_scores,
    compute_mea_saps_modulator,
    compute_rc_barrier,
    compute_rc_mea_saps_sorted_scores,
    compute_sorted_scores,
    compute_true_label_scores,
    entmax15_np,
    fit_entropy_stats,
    fit_residual_ref,
    normalized_entropy_per_sample,
    softmax_np,
    sort_probs_descending,
    unsort_scores,
)


def _make_inner_splits(seed: int, n_tune: int, n_inner_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_half = n_tune // 2
    splits = []
    for s_idx in range(n_inner_splits):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 999, int(s_idx)]))
        perm = rng.permutation(n_tune)
        splits.append((perm[:n_half], perm[n_half:]))
    return splits


def _precompute_rank_arrays(probs: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    n, k = probs.shape
    sorted_probs, sorted_order = sort_probs_descending(probs)
    p1 = sorted_probs[:, 0]
    h_norm = normalized_entropy_per_sample(sorted_probs)
    y = np.asarray(labels, dtype=np.int64)
    ranks_0based = np.empty_like(sorted_order)
    ranks_0based[np.arange(n)[:, None], sorted_order] = np.arange(k)[None, :]
    true_rank0 = ranks_0based[np.arange(n), y]
    delta_tail = (p1[:, None] - sorted_probs[:, 1:]) / (p1[:, None] + 1e-12) if k > 1 else np.zeros((n, 0))
    return {
        "sorted_probs": sorted_probs,
        "sorted_order": sorted_order,
        "p1": p1,
        "h_norm": h_norm,
        "true_rank0": true_rank0,
        "is_top1": true_rank0 == 0,
        "delta_tail": delta_tail,
    }


def tune_rc_mea_saps_inner(
    probs_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    alpha: float,
    seed: int,
    lam_grid: list[float],
    kappa_grid: list[float],
    beta_grid: list[float],
    gamma_grid: list[float],
    eta: float = 0.5,
    n_inner_splits: int = 5,
    pool_size: int = 10000,
    min_stratum_size: int = 30,
    staged: bool = True,
) -> tuple[dict[str, Any], float, tuple[float, float]]:
    """Zero-leakage tuning of RC-SAPS / RC-MEA-SAPS strictly inside D_tune.

    When `staged=True` and beta/gamma grids have non-zero entries:
      - Stage 1 searches (lam, kappa) with beta=0, gamma=0.
      - Stage 2 refines (beta, gamma) plus a 3-point local lam neighborhood around lam*,
        always retaining Stage 1's winning (lam*, kappa*, 0, 0) as candidate floor.

    All auxiliary statistics (R_ref, h_mean, h_std) are estimated STRICTLY on ic_idx
    inside each inner split, and frozen on D_tune for final D_cal / D_test evaluation.
    """
    n_tune, k = probs_tune.shape
    n_half = n_tune // 2
    target = 1.0 - float(alpha)
    k_star = exact_quantile_index(n_half, alpha)
    inner_min_stratum = max(10, int(round(min_stratum_size * (n_half / 5000.0))))
    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)

    pre = _precompute_rank_arrays(probs_tune, labels_tune)
    p1 = pre["p1"]
    h_norm = pre["h_norm"]
    is_top1 = pre["is_top1"]
    true_rank0 = pre["true_rank0"]
    delta_tail = pre["delta_tail"]
    u_p1 = u_tune * p1
    r1_tune = np.clip(1.0 - p1, 0.0, 1.0)

    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)
    split_h_stats = [
        (float(np.mean(h_norm[ic])), float(np.std(h_norm[ic], ddof=0)))
        for ic, _ in inner_splits
    ]
    split_r_refs = [
        float(max(1e-3, float(np.median(r1_tune[ic]))))
        for ic, _ in inner_splits
    ]

    # Cache base_tail / true_base per beta
    base_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    def get_base(beta_val: float) -> tuple[np.ndarray, np.ndarray]:
        b = float(beta_val)
        if b not in base_cache:
            if k > 1:
                w_tail = (1.0 - b) + b * delta_tail
                w_cs = np.cumsum(w_tail, axis=1)
                base_tail = (w_cs - w_tail) + u_tune[:, None] * w_tail
                true_base = np.zeros(n_tune, dtype=np.float64)
                nz = ~is_top1
                true_base[nz] = base_tail[np.nonzero(nz)[0], true_rank0[nz] - 1]
            else:
                base_tail = np.zeros((n_tune, 0), dtype=np.float64)
                true_base = np.zeros(n_tune, dtype=np.float64)
            base_cache[b] = (base_tail, true_base)
        return base_cache[b]

    def eval_tuple(lv: float, kv: float, bv: float, gv: float) -> float:
        base_tail, true_base = get_base(bv)
        obj_sum = 0.0
        for s_idx, (ic, iv) in enumerate(inner_splits):
            hm, hs = split_h_stats[s_idx]
            rr = split_r_refs[s_idx]
            phi = compute_mea_saps_modulator(h_norm, h_mean=hm, h_std=hs, gamma=gv)
            psi = compute_rc_barrier(p1, r_ref=rr, kappa=kv)
            scale = lv * psi * phi
            ic_scores = np.where(is_top1[ic], u_p1[ic], p1[ic] + scale[ic] * true_base[ic])
            q_hat = float("inf") if k_star > ic_scores.shape[0] else float(np.partition(ic_scores, k_star - 1)[k_star - 1])
            top1_in = u_p1[iv] <= q_hat
            if k > 1:
                tail_in = (p1[iv, None] + scale[iv, None] * base_tail[iv]) <= q_hat
                val_sizes = top1_in.astype(np.int64) + np.sum(tail_in, axis=1)
            else:
                val_sizes = top1_in.astype(np.int64)
            val_apss = float(np.mean(val_sizes))
            if eta > 0.0:
                iv_scores = np.where(is_top1[iv], u_p1[iv], p1[iv] + scale[iv] * true_base[iv])
                val_cov = (iv_scores <= q_hat).astype(np.float64)
                val_escv = _fast_escv_nonempty(
                    val_sizes, val_cov, target=target,
                    min_stratum_size=inner_min_stratum, pool_tail_fallback=True,
                )
                obj_sum += val_apss * (1.0 + float(eta) * val_escv)
            else:
                obj_sum += val_apss
        return obj_sum / float(n_inner_splits)

    best_obj = float("inf")
    best_params = {"lam": float(lam_grid[0]), "kappa": float(kappa_grid[0]), "beta": 0.0, "gamma": 0.0}

    # Stage 1: (lam, kappa) with beta=0, gamma=0
    for kv in kappa_grid:
        for lv in lam_grid:
            obj = eval_tuple(float(lv), float(kv), 0.0, 0.0)
            if obj < best_obj - 1e-12:
                best_obj = obj
                best_params = {"lam": float(lv), "kappa": float(kv), "beta": 0.0, "gamma": 0.0}

    has_bg = any(float(b) > 0.0 for b in beta_grid) or any(float(g) > 0.0 for g in gamma_grid)
    if has_bg:
        if staged:
            # Stage 2: local lam neighborhood around Stage-1 lam* + full (beta, gamma)
            lam_sorted = [float(x) for x in lam_grid]
            idx_star = lam_sorted.index(best_params["lam"])
            lo_i = max(0, idx_star - 1)
            hi_i = min(len(lam_sorted), idx_star + 2)
            local_lams = lam_sorted[lo_i:hi_i]
            k_star_val = best_params["kappa"]
            for lv in local_lams:
                for bv in beta_grid:
                    for gv in gamma_grid:
                        if float(bv) == 0.0 and float(gv) == 0.0:
                            continue
                        obj = eval_tuple(lv, k_star_val, float(bv), float(gv))
                        if obj < best_obj - 1e-12:
                            best_obj = obj
                            best_params = {"lam": lv, "kappa": k_star_val, "beta": float(bv), "gamma": float(gv)}
        else:
            for kv in kappa_grid:
                for lv in lam_grid:
                    for bv in beta_grid:
                        for gv in gamma_grid:
                            if float(bv) == 0.0 and float(gv) == 0.0:
                                continue
                            obj = eval_tuple(float(lv), float(kv), float(bv), float(gv))
                            if obj < best_obj - 1e-12:
                                best_obj = obj
                                best_params = {"lam": float(lv), "kappa": float(kv), "beta": float(bv), "gamma": float(gv)}

    r_ref_tune = fit_residual_ref(probs_tune)
    h_stats_tune = fit_entropy_stats(probs_tune)
    return best_params, r_ref_tune, h_stats_tune


def fit_predict_rc_mea_saps(
    probs_cal: np.ndarray,
    labels_cal: np.ndarray,
    cal_indices: np.ndarray,
    probs_test: np.ndarray,
    test_indices: np.ndarray,
    alpha: float,
    seed: int,
    params: dict[str, Any],
    r_ref_tune: float,
    h_stats_tune: tuple[float, float],
    pool_size: int = 10000,
) -> tuple[float, np.ndarray]:
    u_cal = sample_uniforms(seed, "cal", cal_indices, pool_size=pool_size)
    u_test = sample_uniforms(seed, "test", test_indices, pool_size=pool_size)

    sc_cal, ord_cal = compute_rc_mea_saps_sorted_scores(
        probs_cal, u_cal,
        lam=float(params["lam"]), kappa=float(params.get("kappa", 0.0)),
        beta=float(params.get("beta", 0.0)), gamma=float(params.get("gamma", 0.0)),
        r_ref=r_ref_tune, h_mean=h_stats_tune[0], h_std=h_stats_tune[1],
    )
    mat_cal = unsort_scores(sc_cal, ord_cal)
    cal_scores = mat_cal[np.arange(probs_cal.shape[0]), np.asarray(labels_cal, dtype=np.int64)]
    q_hat = conformal_quantile(cal_scores, alpha=alpha)

    sc_test, ord_test = compute_rc_mea_saps_sorted_scores(
        probs_test, u_test,
        lam=float(params["lam"]), kappa=float(params.get("kappa", 0.0)),
        beta=float(params.get("beta", 0.0)), gamma=float(params.get("gamma", 0.0)),
        r_ref=r_ref_tune, h_mean=h_stats_tune[0], h_std=h_stats_tune[1],
    )
    mat_test = unsort_scores(sc_test, ord_test)
    return q_hat, mat_test <= q_hat


def tune_confts_saps_inner(
    logits_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    alpha: float,
    seed: int,
    temp_grid: list[float],
    lam_grid: list[float],
    n_inner_splits: int = 5,
    pool_size: int = 10000,
) -> dict[str, float]:
    """ConfTS-SAPS: jointly tune order-preserving temperature t and lam on D_tune (APSS obj)."""
    n_tune, k = logits_tune.shape
    n_half = n_tune // 2
    k_star = exact_quantile_index(n_half, alpha)
    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)
    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)
    r_tail = np.arange(0, k - 1, dtype=np.float64)[None, :]  # o - 2

    best_apss = float("inf")
    best_params = {"temperature": 1.0, "lam": float(lam_grid[0])}

    for tv in temp_grid:
        t = float(tv)
        probs_t = softmax_np(logits_tune / t)
        pre = _precompute_rank_arrays(probs_t, labels_tune)
        p1 = pre["p1"]
        is_top1 = pre["is_top1"]
        true_rank0 = pre["true_rank0"]
        u_p1 = u_tune * p1
        base_tail = r_tail + u_tune[:, None] if k > 1 else np.zeros((n_tune, 0))
        true_base = np.where(is_top1, 0.0, (true_rank0.astype(np.float64) - 1.0 + u_tune))

        for lv in lam_grid:
            lam = float(lv)
            apss_sum = 0.0
            for ic, iv in inner_splits:
                ic_sc = np.where(is_top1[ic], u_p1[ic], p1[ic] + lam * true_base[ic])
                q_hat = float("inf") if k_star > ic_sc.shape[0] else float(np.partition(ic_sc, k_star - 1)[k_star - 1])
                top1_in = u_p1[iv] <= q_hat
                if k > 1:
                    tail_in = (p1[iv, None] + lam * base_tail[iv]) <= q_hat
                    sizes = top1_in.astype(np.int64) + np.sum(tail_in, axis=1)
                else:
                    sizes = top1_in.astype(np.int64)
                apss_sum += float(np.mean(sizes))
            mean_apss = apss_sum / float(n_inner_splits)
            if mean_apss < best_apss - 1e-12:
                best_apss = mean_apss
                best_params = {"temperature": t, "lam": lam}
    return best_params


def tune_entmax_saps_inner(
    logits_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    alpha: float,
    seed: int,
    temp_grid: list[float],
    lam_grid: list[float],
    n_inner_splits: int = 5,
    pool_size: int = 10000,
) -> dict[str, float]:
    """Entmax-SAPS: jointly tune (t, lam) strictly inside D_tune (APSS obj)."""
    n_tune, k = logits_tune.shape
    n_half = n_tune // 2
    k_star = exact_quantile_index(n_half, alpha)
    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)
    inner_splits = _make_inner_splits(seed, n_tune, n_inner_splits)
    y_tune = np.asarray(labels_tune, dtype=np.int64)

    best_apss = float("inf")
    best_params = {"temperature": 1.0, "lam": float(lam_grid[0])}

    # Precompute pure probability prefix & true-rank unit lam multipliers per temperature
    for tv in temp_grid:
        t = float(tv)
        scaled = logits_tune / t
        em = entmax15_np(scaled)
        sorted_order = np.argsort(-scaled, axis=1, kind="mergesort")
        sorted_em = np.take_along_axis(em, sorted_order, axis=1)
        ranks_0 = np.empty_like(sorted_order)
        ranks_0[np.arange(n_tune)[:, None], sorted_order] = np.arange(k)[None, :]
        tr0 = ranks_0[np.arange(n_tune), y_tune]

        em_cs = np.cumsum(sorted_em, axis=1)
        em_pref = em_cs - sorted_em
        base_prob = em_pref + u_tune[:, None] * sorted_em
        # Coefficient of lam at 0-based rank r: 0 for r==0, (r - 1 + u) for r>=1
        lam_coeff = np.zeros((n_tune, k), dtype=np.float64)
        if k > 1:
            r_idx = np.arange(1, k, dtype=np.float64)[None, :]
            lam_coeff[:, 1:] = (r_idx - 1.0) + u_tune[:, None]

        true_bp = base_prob[np.arange(n_tune), tr0]
        true_lc = lam_coeff[np.arange(n_tune), tr0]

        for lv in lam_grid:
            lam = float(lv)
            scores_all = true_bp + lam * true_lc
            apss_sum = 0.0
            for ic, iv in inner_splits:
                ic_sc = scores_all[ic]
                q_hat = float("inf") if k_star > ic_sc.shape[0] else float(np.partition(ic_sc, k_star - 1)[k_star - 1])
                sizes = np.sum((base_prob[iv] + lam * lam_coeff[iv]) <= q_hat, axis=1)
                apss_sum += float(np.mean(sizes))
            mean_apss = apss_sum / float(n_inner_splits)
            if mean_apss < best_apss - 1e-12:
                best_apss = mean_apss
                best_params = {"temperature": t, "lam": lam}
    return best_params


def fit_predict_entmax_saps(
    logits_cal: np.ndarray,
    labels_cal: np.ndarray,
    cal_indices: np.ndarray,
    logits_test: np.ndarray,
    test_indices: np.ndarray,
    alpha: float,
    seed: int,
    params: dict[str, float],
    pool_size: int = 10000,
) -> tuple[float, np.ndarray]:
    u_cal = sample_uniforms(seed, "cal", cal_indices, pool_size=pool_size)
    u_test = sample_uniforms(seed, "test", test_indices, pool_size=pool_size)
    t = float(params["temperature"])
    lam = float(params["lam"])

    sc_cal, ord_cal = compute_entmax_saps_sorted_scores(logits_cal, u_cal, lam=lam, temperature=t)
    mat_cal = unsort_scores(sc_cal, ord_cal)
    cal_scores = mat_cal[np.arange(logits_cal.shape[0]), np.asarray(labels_cal, dtype=np.int64)]
    q_hat = conformal_quantile(cal_scores, alpha=alpha)

    sc_test, ord_test = compute_entmax_saps_sorted_scores(logits_test, u_test, lam=lam, temperature=t)
    mat_test = unsort_scores(sc_test, ord_test)
    return q_hat, mat_test <= q_hat


def fit_predict_clustered_saps(
    probs_tune: np.ndarray,
    labels_tune: np.ndarray,
    tune_indices: np.ndarray,
    probs_cal: np.ndarray,
    labels_cal: np.ndarray,
    cal_indices: np.ndarray,
    probs_test: np.ndarray,
    test_indices: np.ndarray,
    alpha: float,
    seed: int,
    lam_grid: list[float],
    n_clusters: int = 4,
    min_class_count: int = 5,
    n_inner_splits: int = 5,
    pool_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Clustered-SAPS: cluster classes strictly on D_tune q75 SAPS score,
    calibrate exact Mondrian cluster quantiles on D_cal.

    Returns:
        q_hats: (M,) cluster quantiles.
        pred_sets: (N_test, K) boolean prediction sets.
        cluster_of_class: (K,) int cluster assignments.
        best_lam: tuned SAPS lambda from D_tune.
    """
    k = probs_tune.shape[1]
    saps_grid = [{"lam": float(l)} for l in lam_grid]
    bp, _ = tune_hyperparams_inner(
        probs_tune, labels_tune, tune_indices, "SAPS", alpha, seed,
        saps_grid, n_inner_splits=n_inner_splits, pool_size=pool_size,
    )
    lam = float(bp["lam"])

    u_tune = sample_uniforms(seed, "tune", tune_indices, pool_size=pool_size)
    tune_scores = compute_true_label_scores(probs_tune, labels_tune, "SAPS", u=u_tune, lam=lam)
    y_tune = np.asarray(labels_tune, dtype=np.int64)

    valid_cls = []
    valid_q75 = []
    for c in range(k):
        mask = y_tune == c
        if int(np.sum(mask)) >= min_class_count:
            valid_cls.append(c)
            valid_q75.append(float(np.quantile(tune_scores[mask], 0.75)))

    m_eff = min(int(n_clusters), max(1, len(valid_cls)))
    cluster_of = np.full(k, m_eff // 2, dtype=np.int64)
    if valid_cls:
        order = np.argsort(np.asarray(valid_q75), kind="mergesort")
        groups = np.array_split(order, m_eff)
        for gid, grp in enumerate(groups):
            for idx_in_v in grp:
                cluster_of[valid_cls[int(idx_in_v)]] = int(gid)

    # Exact finite-sample Mondrian cluster quantiles strictly on D_cal
    u_cal = sample_uniforms(seed, "cal", cal_indices, pool_size=pool_size)
    cal_scores = compute_true_label_scores(probs_cal, labels_cal, "SAPS", u=u_cal, lam=lam)
    y_cal = np.asarray(labels_cal, dtype=np.int64)
    cal_clusters = cluster_of[y_cal]

    q_hats = np.empty(m_eff, dtype=np.float64)
    for gid in range(m_eff):
        g_scores = cal_scores[cal_clusters == gid]
        q_hats[gid] = conformal_quantile(g_scores, alpha=alpha)

    u_test = sample_uniforms(seed, "test", test_indices, pool_size=pool_size)
    sc_test, ord_test = compute_sorted_scores(probs_test, "SAPS", u=u_test, lam=lam)
    mat_test = unsort_scores(sc_test, ord_test)
    class_thresh = q_hats[cluster_of][None, :]
    pred_sets = mat_test <= class_thresh
    return q_hats, pred_sets, cluster_of, lam
