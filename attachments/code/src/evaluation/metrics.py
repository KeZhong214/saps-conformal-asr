"""Evaluation metrics for conformal prediction and classifier calibration."""

from __future__ import annotations

from typing import Sequence

import numpy as np

DEFAULT_SSCV_BINS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 6),
    (7, 10),
    (11, 20),
    (21, 100),
)


def marginal_coverage(pred_sets: np.ndarray, labels: np.ndarray) -> float:
    """Empirical marginal coverage: mean_i 1{y_i in C(x_i)}."""
    ps = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if ps.shape[0] == 0:
        return float("nan")
    return float(np.mean(ps[np.arange(ps.shape[0]), y]))


def average_set_size(pred_sets: np.ndarray) -> float:
    """Average Prediction Set Size (APSS): mean_i |C(x_i)|."""
    ps = np.asarray(pred_sets, dtype=bool)
    if ps.shape[0] == 0:
        return float("nan")
    return float(np.mean(np.sum(ps, axis=1)))


def empty_set_rate(pred_sets: np.ndarray) -> float:
    """Fraction of test samples with empty prediction sets |C(x_i)| == 0."""
    ps = np.asarray(pred_sets, dtype=bool)
    if ps.shape[0] == 0:
        return float("nan")
    return float(np.mean(np.sum(ps, axis=1) == 0))


def escv(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    min_stratum_size: int = 30,
    exclude_empty: bool = True,
) -> tuple[float, float, int]:
    """Exact-Size Conditional Coverage Violation (ESCV, Huang et al. ICML 2024).

    For each exact set size j with |J_j| >= min_stratum_size:
        v_j = max(0, (1 - alpha) - Cov(J_j))

    Per Huang et al. (ICML 2024, Section 4.1), `exclude_empty=True` restricts strata to
    non-empty sets j in {1, ..., K} so size-0 empty sets (reported separately via
    `empty_rate`) do not artificially saturate ESCV at 1 - alpha.

    Returns:
        escv_max: max_j v_j (primary Task Book metric)
        escv_weighted: sum_j (|J_j| / sum |J|) * v_j across valid strata
        n_valid_strata: count of strata meeting min_stratum_size
    """
    ps = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if ps.shape[0] == 0:
        return 0.0, 0.0, 0

    sizes = np.sum(ps, axis=1)
    covered = ps[np.arange(ps.shape[0]), y].astype(np.float64)
    target = 1.0 - float(alpha)

    unique_sizes, counts = np.unique(sizes, return_counts=True)
    max_viol = 0.0
    weighted_sum = 0.0
    total_valid = 0
    n_valid = 0

    for sz, cnt in zip(unique_sizes, counts):
        if exclude_empty and int(sz) == 0:
            continue
        if int(cnt) < min_stratum_size:
            continue
        cov_s = float(np.mean(covered[sizes == sz]))
        viol_s = max(0.0, target - cov_s)
        if viol_s > max_viol:
            max_viol = viol_s
        weighted_sum += float(cnt) * viol_s
        total_valid += int(cnt)
        n_valid += 1

    escv_weighted = weighted_sum / total_valid if total_valid > 0 else 0.0
    return float(max_viol), float(escv_weighted), int(n_valid)


def sscv(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    min_stratum_size: int = 30,
    bins: Sequence[tuple[int, int]] = DEFAULT_SSCV_BINS,
) -> float:
    """Size-Stratified Coverage Violation (SSCV, Angelopoulos et al. ICLR 2021).

    Evaluates max under-coverage across inclusive bins (lo, hi) with count >= min_stratum_size.
    Default bins: [0-1], [2-3], [4-6], [7-10], [11-20], [21-100].
    """
    ps = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if ps.shape[0] == 0:
        return 0.0

    sizes = np.sum(ps, axis=1)
    covered = ps[np.arange(ps.shape[0]), y].astype(np.float64)
    target = 1.0 - float(alpha)
    max_sz = int(np.max(sizes))

    max_viol = 0.0
    bin_list = list(bins)
    if bin_list and max_sz > bin_list[-1][1]:
        bin_list[-1] = (bin_list[-1][0], max_sz)

    for lo, hi in bin_list:
        mask = (sizes >= lo) & (sizes <= hi)
        if int(np.sum(mask)) < min_stratum_size:
            continue
        cov_b = float(np.mean(covered[mask]))
        viol_b = max(0.0, target - cov_b)
        if viol_b > max_viol:
            max_viol = viol_b
    return float(max_viol)


def wccg_class(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    min_group_size: int = 20,
) -> float:
    """Worst-Class Coverage Gap: max_c max(0, (1 - alpha) - Cov(Y = c))."""
    ps = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if ps.shape[0] == 0:
        return 0.0
    covered = ps[np.arange(ps.shape[0]), y].astype(np.float64)
    target = 1.0 - float(alpha)

    max_gap = 0.0
    classes, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(classes, counts):
        if int(cnt) < min_group_size:
            continue
        gap = max(0.0, target - float(np.mean(covered[y == cls])))
        if gap > max_gap:
            max_gap = gap
    return float(max_gap)


def wccg_confidence(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    alpha: float,
    n_bins: int = 10,
    min_group_size: int = 30,
) -> float:
    """Worst Top-1 confidence decile coverage gap."""
    ps = np.asarray(pred_sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64)
    n = ps.shape[0]
    if n == 0:
        return 0.0
    msp = np.max(p, axis=1)
    covered = ps[np.arange(n), y].astype(np.float64)
    target = 1.0 - float(alpha)

    # Rank-based equal-count quantile groups so ties never collapse bins
    order = np.argsort(msp, kind="mergesort")
    groups = np.array_split(order, n_bins)
    max_gap = 0.0
    for grp in groups:
        if grp.size < min_group_size:
            continue
        gap = max(0.0, target - float(np.mean(covered[grp])))
        if gap > max_gap:
            max_gap = gap
    return float(max_gap)


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Standard equal-width Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = p.shape[0]
    if n == 0:
        return 0.0
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc_b = float(np.mean(correct[mask]))
        conf_b = float(np.mean(conf[mask]))
        ece_val += (cnt / n) * abs(acc_b - conf_b)
    return float(ece_val)


def reliability_diagram_bins(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, np.ndarray]:
    """Compute per-bin accuracy, confidence, and counts for reliability diagrams."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    accs = np.zeros(n_bins, dtype=np.float64)
    confs = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        counts[b] = cnt
        if cnt > 0:
            accs[b] = float(np.mean(correct[mask]))
            confs[b] = float(np.mean(conf[mask]))
    return {"edges": edges, "centers": centers, "accuracies": accs, "confidences": confs, "counts": counts}


def negative_log_likelihood(
    probs: np.ndarray,
    labels: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Mean Negative Log-Likelihood (cross-entropy loss) in nats."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if p.shape[0] == 0:
        return 0.0
    p_true = np.clip(p[np.arange(p.shape[0]), y], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def mean_normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Mean Shannon entropy normalized by log(K), lying in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    k = p.shape[1]
    if k <= 1:
        return 0.0
    p_clip = np.clip(p, eps, 1.0)
    ent = -np.sum(p * np.log(p_clip), axis=1)
    return float(np.mean(ent / np.log(float(k))))


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int = 1) -> float:
    """Top-k classification accuracy."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    k_eff = min(k, p.shape[1])
    order = np.argsort(-p, axis=1, kind="mergesort")[:, :k_eff]
    hits = np.any(order == y[:, None], axis=1)
    return float(np.mean(hits))


def evaluate_prediction_sets(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    alpha: float,
    min_stratum_size: int = 30,
) -> dict[str, float]:
    """Compute all Round 1 conformal evaluation metrics for a single run."""
    escv_max, escv_w, escv_strata = escv(
        pred_sets=pred_sets,
        labels=labels,
        alpha=alpha,
        min_stratum_size=min_stratum_size,
        exclude_empty=True,
    )
    escv_all, _, _ = escv(
        pred_sets=pred_sets,
        labels=labels,
        alpha=alpha,
        min_stratum_size=min_stratum_size,
        exclude_empty=False,
    )
    return {
        "coverage": marginal_coverage(pred_sets, labels),
        "apss": average_set_size(pred_sets),
        "empty_rate": empty_set_rate(pred_sets),
        "escv": escv_max,
        "escv_weighted": escv_w,
        "escv_num_strata": float(escv_strata),
        "escv_including_empty": escv_all,
        "sscv": sscv(pred_sets, labels, alpha=alpha, min_stratum_size=min_stratum_size),
        "wccg_class": wccg_class(pred_sets, labels, alpha=alpha, min_group_size=20),
        "wccg_conf": wccg_confidence(
            pred_sets, labels, probs, alpha=alpha, n_bins=10, min_group_size=min_stratum_size
        ),
    }
