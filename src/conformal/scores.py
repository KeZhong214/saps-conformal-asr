"""Exact vectorized nonconformity score functions for conformal prediction.

Implements:
- LAC / THR (Sadinle et al., 2019)
- APS (Romano et al., NeurIPS 2020)
- RAPS with continuous randomized penalty (Angelopoulos et al., ICLR 2021)
- SAPS (Huang et al., ICML 2024, arXiv:2310.06430)

All functions sort probabilities in descending order with stable ascending
class-index tie-breaking (`kind="mergesort"`) and operate in float64 precision.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

MethodName = Literal[
    "LAC", "APS", "RAPS", "SAPS", "MEA-SAPS", "MEA_SAPS",
    "RC-SAPS", "RC-MEA-SAPS", "ENTMAX-SAPS",
]


def entmax15_np(logits: np.ndarray) -> np.ndarray:
    """Exact closed-form vectorized 1.5-Entmax simplex projection in O(K log K).

    Shifts logits by row maximum before halving for exact shift-invariance and
    numerical stability: h = (logits - max(logits)) / 2.
    Output satisfies p >= 0, sum(p) == 1, exact trailing zeros, and order preservation.
    """
    s = np.asarray(logits, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError(f"Expected 2D logits matrix (N, K), got shape {s.shape}")
    n, k = s.shape
    h = 0.5 * (s - np.max(s, axis=1, keepdims=True))
    h_sorted = np.sort(h, axis=1)[:, ::-1]

    m1 = np.cumsum(h_sorted, axis=1)
    m2 = np.cumsum(h_sorted * h_sorted, axis=1)
    rhos = np.arange(1, k + 1, dtype=np.float64)[None, :]
    disc = np.maximum(0.0, m1 * m1 - rhos * (m2 - 1.0))
    tau_all = (m1 - np.sqrt(disc)) / rhos

    valid = h_sorted > tau_all
    # Because h_sorted is descending, valid rows form a prefix starting at rho=1
    rho_star = np.sum(valid, axis=1) - 1
    rho_star = np.clip(rho_star, 0, k - 1)
    tau_star = tau_all[np.arange(n), rho_star][:, None]

    probs = np.maximum(0.0, h - tau_star) ** 2
    # Renormalize only to eliminate ~1e-16 floating-point drift if sum > 0
    row_sum = np.sum(probs, axis=1, keepdims=True)
    probs = np.where(row_sum > 0.0, probs / row_sum, 1.0 / float(k))
    return probs


def fit_residual_ref(probs_ref: np.ndarray, floor: float = 1e-3) -> float:
    """Fit R_ref = max(floor, median(1 - pi_(1))) strictly on reference split."""
    p = np.asarray(probs_ref, dtype=np.float64)
    r1 = 1.0 - np.max(p, axis=1)
    return float(max(floor, float(np.median(r1))))


def compute_rc_barrier(
    p1: np.ndarray,
    r_ref: float,
    kappa: float,
    tau: float = 0.005,
    low: float = 0.25,
    high: float = 8.0,
) -> np.ndarray:
    """Bounded residual-confidence barrier psi_kappa(x) for anti-collapse scaling."""
    if float(kappa) == 0.0:
        return np.ones(p1.shape[0], dtype=np.float64)
    r1 = np.clip(1.0 - p1, 0.0, 1.0)
    ratio = (float(r_ref) + float(tau)) / (r1 + float(tau))
    return np.clip(ratio ** float(kappa), float(low), float(high))


def normalized_entropy_per_sample(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute normalized Shannon entropy H_tilde(x) in [0, 1] per sample."""
    p = np.asarray(probs, dtype=np.float64)
    k = p.shape[1]
    if k <= 1:
        return np.zeros(p.shape[0], dtype=np.float64)
    p_clip = np.clip(p, eps, 1.0)
    ent = -np.sum(p * np.log(p_clip), axis=1)
    return np.clip(ent / np.log(float(k)), 0.0, 1.0)


def fit_entropy_stats(probs_ref: np.ndarray, eps: float = 1e-12) -> tuple[float, float]:
    """Fit (mean, std) of normalized entropy strictly on reference split (e.g. D_tune)."""
    h = normalized_entropy_per_sample(probs_ref, eps=eps)
    return float(np.mean(h)), float(np.std(h, ddof=0))


def compute_mea_saps_modulator(
    h_norm: np.ndarray,
    h_mean: float,
    h_std: float,
    gamma: float,
) -> np.ndarray:
    """Scale-invariant standardized entropy modulator phi_gamma(x) = exp(gamma * z_H(x))."""
    if float(gamma) == 0.0:
        return np.ones(h_norm.shape[0], dtype=np.float64)
    z_h = np.clip((float(h_mean) - h_norm) / (float(h_std) + 1e-6), -3.0, 3.0)
    return np.exp(float(gamma) * z_h)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax in float64 along the last axis."""
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def sort_probs_descending(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort class probabilities descending with stable ascending-index tie-breaking.

    Returns:
        sorted_probs: (N, K) float64 descending probabilities.
        sorted_order: (N, K) int64 class indices at each sorted rank.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D probability matrix (N, K), got shape {p.shape}")
    # mergesort is stable, so equal probabilities preserve ascending class index order
    sorted_order = np.argsort(-p, axis=1, kind="mergesort")
    sorted_probs = np.take_along_axis(p, sorted_order, axis=1)
    return sorted_probs, sorted_order


def unsort_scores(sorted_scores: np.ndarray, sorted_order: np.ndarray) -> np.ndarray:
    """Map scores aligned with descending probability rank back to class indices."""
    n, k = sorted_scores.shape
    out = np.empty((n, k), dtype=np.float64)
    rows = np.arange(n)[:, None]
    out[rows, sorted_order] = sorted_scores
    return out


def compute_sorted_scores(
    probs: np.ndarray,
    method: str,
    u: np.ndarray | None = None,
    lam: float = 0.01,
    k_reg: int = 1,
    beta: float = 0.0,
    gamma: float = 0.0,
    h_mean: float = 0.0,
    h_std: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nonconformity scores ordered by descending probability rank.

    Args:
        probs: (N, K) probability matrix.
        method: One of {"LAC", "APS", "RAPS", "SAPS", "MEA-SAPS"} (case-insensitive).
        u: Optional (N,) uniform random variables in [0, 1]. Required for randomized
           methods (APS, RAPS, SAPS, MEA-SAPS).
        lam: Regularization/ranking penalty parameter for RAPS/SAPS/MEA-SAPS.
        k_reg: Regularization rank threshold (1-based) for RAPS.
        beta: Relative Top-1 margin drop weight in [0, 1) for MEA-SAPS.
        gamma: Standardized entropy modulator strength >= 0 for MEA-SAPS.
        h_mean: Reference mean normalized entropy fitted strictly on D_tune.
        h_std: Reference std normalized entropy fitted strictly on D_tune.

    Returns:
        sorted_scores: (N, K) float64 scores aligned with sorted_order.
        sorted_order: (N, K) int64 class indices at each rank.
    """
    m = method.upper().replace("_", "-")
    sorted_probs, sorted_order = sort_probs_descending(probs)
    n, k = sorted_probs.shape

    if m == "LAC":
        return 1.0 - sorted_probs, sorted_order

    if u is None:
        raise ValueError(f"Randomized variable u must be provided for method {m}")
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    if u_arr.shape[0] != n:
        raise ValueError(f"u length ({u_arr.shape[0]}) does not match N ({n})")
    if np.any((u_arr < 0.0) | (u_arr > 1.0)):
        raise ValueError("All values of u must lie in [0, 1]")
    u_col = u_arr[:, None]

    if m == "APS":
        cumsum = np.cumsum(sorted_probs, axis=1)
        prefix = cumsum - sorted_probs
        sorted_scores = prefix + u_col * sorted_probs
        return sorted_scores, sorted_order

    if m == "RAPS":
        if lam < 0.0:
            raise ValueError(f"RAPS lam must be >= 0, got {lam}")
        if k_reg < 0:
            raise ValueError(f"RAPS k_reg must be >= 0, got {k_reg}")
        ranks_1based = np.arange(1, k + 1, dtype=np.float64)[None, :]
        penalty = float(lam) * (ranks_1based > float(k_reg)).astype(np.float64)
        aug_probs = sorted_probs + penalty
        aug_cumsum = np.cumsum(aug_probs, axis=1)
        aug_prefix = aug_cumsum - aug_probs
        sorted_scores = aug_prefix + u_col * aug_probs
        return sorted_scores, sorted_order

    if m == "SAPS":
        if lam < 0.0:
            raise ValueError(f"SAPS lam must be >= 0, got {lam}")
        sorted_scores = np.empty((n, k), dtype=np.float64)
        p1 = sorted_probs[:, 0]
        # o = 1 (0-based rank 0): u * pi_(1)
        sorted_scores[:, 0] = u_arr * p1
        if k > 1:
            # o >= 2 (0-based rank r >= 1, so o - 2 = r - 1): pi_(1) + (o - 2 + u) * lam
            r_tail = np.arange(1, k, dtype=np.float64)[None, :]  # o - 1
            sorted_scores[:, 1:] = p1[:, None] + (r_tail - 1.0 + u_col) * float(lam)
        return sorted_scores, sorted_order

    if m == "MEA-SAPS":
        if lam < 0.0:
            raise ValueError(f"MEA-SAPS lam must be >= 0, got {lam}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"MEA-SAPS beta must be in [0, 1), got {beta}")
        if gamma < 0.0:
            raise ValueError(f"MEA-SAPS gamma must be >= 0, got {gamma}")
        sorted_scores = np.empty((n, k), dtype=np.float64)
        p1 = sorted_probs[:, 0]
        sorted_scores[:, 0] = u_arr * p1
        if k > 1:
            # Relative Top-1 margin drop delta_j in [0, 1]
            delta_tail = (p1[:, None] - sorted_probs[:, 1:]) / (p1[:, None] + 1e-12)
            w_tail = (1.0 - float(beta)) + float(beta) * delta_tail
            w_cumsum = np.cumsum(w_tail, axis=1)
            w_prefix = w_cumsum - w_tail
            h_norm = normalized_entropy_per_sample(sorted_probs)
            phi = compute_mea_saps_modulator(h_norm, h_mean=h_mean, h_std=h_std, gamma=gamma)
            sorted_scores[:, 1:] = p1[:, None] + float(lam) * phi[:, None] * (
                w_prefix + u_col * w_tail
            )
        return sorted_scores, sorted_order

    if m in ("RC-SAPS", "RC-MEA-SAPS"):
        raise ValueError("Use compute_rc_mea_saps_sorted_scores with explicit r_ref and kappa")

    if m == "ENTMAX-SAPS":
        raise ValueError("Use compute_entmax_saps_sorted_scores with explicit logits")

    raise ValueError(f"Unknown conformal method: {method!r}")


def compute_rc_mea_saps_sorted_scores(
    probs: np.ndarray,
    u: np.ndarray,
    lam: float,
    kappa: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    r_ref: float = 0.05,
    h_mean: float = 0.0,
    h_std: float = 1.0,
    tau: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized sorted scores for RC-SAPS (beta=gamma=0) and RC-MEA-SAPS."""
    if lam < 0.0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    if kappa < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa}")
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must be in [0, 1), got {beta}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")

    sorted_probs, sorted_order = sort_probs_descending(probs)
    n, k = sorted_probs.shape
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    u_col = u_arr[:, None]
    p1 = sorted_probs[:, 0]

    sorted_scores = np.empty((n, k), dtype=np.float64)
    sorted_scores[:, 0] = u_arr * p1
    if k > 1:
        delta_tail = (p1[:, None] - sorted_probs[:, 1:]) / (p1[:, None] + 1e-12)
        w_tail = (1.0 - float(beta)) + float(beta) * delta_tail
        w_cumsum = np.cumsum(w_tail, axis=1)
        w_prefix = w_cumsum - w_tail
        h_norm = normalized_entropy_per_sample(sorted_probs)
        phi = compute_mea_saps_modulator(h_norm, h_mean=h_mean, h_std=h_std, gamma=gamma)
        psi = compute_rc_barrier(p1, r_ref=r_ref, kappa=kappa, tau=tau)
        sorted_scores[:, 1:] = p1[:, None] + float(lam) * (psi * phi)[:, None] * (
            w_prefix + u_col * w_tail
        )
    return sorted_scores, sorted_order


def compute_entmax_saps_sorted_scores(
    logits: np.ndarray,
    u: np.ndarray,
    lam: float,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous randomized Entmax-SAPS score preserving exact original logit ranking.

    m_1(x) = pi_tilde_(1)(x), m_j(x) = pi_tilde_(j)(x) + lam for j >= 2.
    """
    if lam < 0.0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    em_probs = entmax15_np(scaled)
    # Sort strictly by original scaled logits so zero-tail ties preserve exact logit rank
    sorted_order = np.argsort(-scaled, axis=1, kind="mergesort")
    sorted_em = np.take_along_axis(em_probs, sorted_order, axis=1)
    n, k = sorted_em.shape
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    u_col = u_arr[:, None]

    m_weights = sorted_em.copy()
    if k > 1:
        m_weights[:, 1:] += float(lam)
    m_cumsum = np.cumsum(m_weights, axis=1)
    m_prefix = m_cumsum - m_weights
    sorted_scores = m_prefix + u_col * m_weights
    return sorted_scores, sorted_order


def compute_score_matrix(
    probs: np.ndarray,
    method: str,
    u: np.ndarray | None = None,
    lam: float = 0.01,
    k_reg: int = 1,
    beta: float = 0.0,
    gamma: float = 0.0,
    h_mean: float = 0.0,
    h_std: float = 1.0,
) -> np.ndarray:
    """Compute full (N, K) nonconformity score matrix indexed by original class id."""
    sorted_scores, sorted_order = compute_sorted_scores(
        probs=probs,
        method=method,
        u=u,
        lam=lam,
        k_reg=k_reg,
        beta=beta,
        gamma=gamma,
        h_mean=h_mean,
        h_std=h_std,
    )
    return unsort_scores(sorted_scores, sorted_order)


def compute_true_label_scores(
    probs: np.ndarray,
    labels: np.ndarray,
    method: str,
    u: np.ndarray | None = None,
    lam: float = 0.01,
    k_reg: int = 1,
    beta: float = 0.0,
    gamma: float = 0.0,
    h_mean: float = 0.0,
    h_std: float = 1.0,
) -> np.ndarray:
    """Compute (N,) nonconformity scores for ground-truth labels."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = probs.shape[0]
    if y.shape[0] != n:
        raise ValueError(f"labels length ({y.shape[0]}) does not match N ({n})")
    m = method.upper().replace("_", "-")
    if m == "LAC":
        p = np.asarray(probs, dtype=np.float64)
        return 1.0 - p[np.arange(n), y]
    score_mat = compute_score_matrix(
        probs=probs,
        method=m,
        u=u,
        lam=lam,
        k_reg=k_reg,
        beta=beta,
        gamma=gamma,
        h_mean=h_mean,
        h_std=h_std,
    )
    return score_mat[np.arange(n), y]


def build_prediction_sets(
    probs: np.ndarray,
    q_hat: float,
    method: str,
    u: np.ndarray | None = None,
    lam: float = 0.01,
    k_reg: int = 1,
    beta: float = 0.0,
    gamma: float = 0.0,
    h_mean: float = 0.0,
    h_std: float = 1.0,
) -> np.ndarray:
    """Construct boolean (N, K) prediction sets {y : S(x, y, u) <= q_hat}.

    Does NOT force non-empty sets so LAC/THR empty_rate is reported faithfully.
    """
    score_mat = compute_score_matrix(
        probs=probs,
        method=method,
        u=u,
        lam=lam,
        k_reg=k_reg,
        beta=beta,
        gamma=gamma,
        h_mean=h_mean,
        h_std=h_std,
    )
    return score_mat <= q_hat
