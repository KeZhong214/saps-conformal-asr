"""Comprehensive unit tests for conformal scoring, exact quantile, splitting, and metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.conformal.predictor import (
    conformal_quantile,
    exact_quantile_index,
    fit_and_predict_split,
    make_disjoint_split,
    sample_uniforms,
    tune_hyperparams_inner,
    verify_splits_disjoint,
)
from src.conformal.scores import (
    build_prediction_sets,
    compute_score_matrix,
    compute_sorted_scores,
    compute_true_label_scores,
    softmax_np,
)
from src.evaluation.metrics import (
    average_set_size,
    empty_set_rate,
    escv,
    expected_calibration_error,
    marginal_coverage,
    negative_log_likelihood,
    sscv,
    wccg_class,
    wccg_confidence,
)


def test_exact_quantile_index_and_boundary():
    # Exact Task Book cases
    assert exact_quantile_index(4000, 0.10) == 3601
    assert exact_quantile_index(4000, 0.05) == 3801
    assert exact_quantile_index(9, 0.10) == 9
    assert exact_quantile_index(9, 0.05) == 10  # ceil(10 * 0.95) = 10 > 9

    # Floating-point trap: 100 * (1.0 - 0.14) == 86.00000000000001 in IEEE-754
    assert exact_quantile_index(99, 0.14) == 86

    # Order statistic value check
    scores = np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6])
    assert conformal_quantile(scores, alpha=0.10) == pytest.approx(0.9)
    # k* = ceil(10 * 0.8) = 8 -> 8th smallest = 0.8
    assert conformal_quantile(scores, alpha=0.20) == pytest.approx(0.8)
    # k* > n_cal -> +inf
    assert math.isinf(conformal_quantile(scores, alpha=0.05))
    assert conformal_quantile(scores, alpha=0.05) > 0


def test_finite_sample_exchangeability_coverage_lower_bound():
    rng = np.random.default_rng(1234)
    n_cal, n_test, alpha = 200, 500, 0.10
    coverages = []
    for _ in range(300):
        all_scores = rng.uniform(0.0, 1.0, size=n_cal + n_test)
        q_hat = conformal_quantile(all_scores[:n_cal], alpha)
        coverages.append(float(np.mean(all_scores[n_cal:] <= q_hat)))
    mean_cov = float(np.mean(coverages))
    # Theoretical expectation is k* / (n_cal + 1) = ceil(201 * 0.9) / 201 = 181 / 201 ≈ 0.9005
    expected = exact_quantile_index(n_cal, alpha) / (n_cal + 1)
    assert abs(mean_cov - expected) < 0.005


@pytest.mark.parametrize("method,kwargs", [
    ("APS", {}),
    ("RAPS", {"lam": 0.05, "k_reg": 2}),
    ("RAPS", {"lam": 0.12, "k_reg": 1}),
    ("SAPS", {"lam": 0.07}),
    ("SAPS", {"lam": 0.20}),
])
def test_score_interval_contiguity_and_monotonicity(method: str, kwargs: dict):
    probs = np.array([
        [0.45, 0.25, 0.15, 0.10, 0.05],
        [0.30, 0.30, 0.20, 0.15, 0.05],  # tie test
        [0.92, 0.03, 0.02, 0.02, 0.01],
    ])
    n = probs.shape[0]
    s_u0, order0 = compute_sorted_scores(probs, method, u=np.zeros(n), **kwargs)
    s_u1, order1 = compute_sorted_scores(probs, method, u=np.ones(n), **kwargs)
    s_um, _ = compute_sorted_scores(probs, method, u=np.full(n, 0.37), **kwargs)

    assert np.array_equal(order0, order1)
    # Exact contiguity: upper endpoint of rank r equals lower endpoint of rank r+1
    assert np.allclose(s_u1[:, :-1], s_u0[:, 1:], atol=1e-12)
    # Monotonicity in rank for fixed u
    assert np.all(np.diff(s_um, axis=1) >= -1e-12)
    # Monotonicity in u for fixed rank
    assert np.all(s_u0 <= s_um + 1e-12)
    assert np.all(s_um <= s_u1 + 1e-12)


def test_raps_zero_lambda_equals_aps_and_tie_breaking():
    probs = np.array([[0.25, 0.25, 0.25, 0.25], [0.1, 0.4, 0.4, 0.1]])
    u = np.array([0.3, 0.8])
    s_aps = compute_score_matrix(probs, "APS", u=u)
    s_raps0 = compute_score_matrix(probs, "RAPS", u=u, lam=0.0, k_reg=2)
    assert np.allclose(s_aps, s_raps0, atol=1e-12)

    # Stable ascending class-index tie breaking:
    # For row 0 (all 0.25), class 0 gets rank 1, class 1 rank 2, ...
    assert s_aps[0, 0] < s_aps[0, 1] < s_aps[0, 2] < s_aps[0, 3]
    # For row 1 (class 1 & 2 tied at 0.4), class 1 gets rank 1, class 2 gets rank 2
    assert s_aps[1, 1] < s_aps[1, 2] < s_aps[1, 0] < s_aps[1, 3]


def test_saps_exact_closed_form():
    probs = np.array([[0.1, 0.6, 0.2, 0.1]])  # sorted: cls 1 (0.6), cls 2 (0.2), cls 0 (0.1), cls 3 (0.1)
    u = np.array([0.4])
    lam = 0.05
    mat = compute_score_matrix(probs, "SAPS", u=u, lam=lam)
    assert mat[0, 1] == pytest.approx(0.4 * 0.6, abs=1e-12)                 # o = 1
    assert mat[0, 2] == pytest.approx(0.6 + (2 - 2 + 0.4) * lam, abs=1e-12) # o = 2
    assert mat[0, 0] == pytest.approx(0.6 + (3 - 2 + 0.4) * lam, abs=1e-12) # o = 3 (tie -> idx 0 first)
    assert mat[0, 3] == pytest.approx(0.6 + (4 - 2 + 0.4) * lam, abs=1e-12) # o = 4


def test_lac_allows_empty_sets():
    probs = np.array([[0.4, 0.3, 0.3], [0.9, 0.05, 0.05]])
    ps = build_prediction_sets(probs, q_hat=0.5, method="LAC")
    assert empty_set_rate(ps) == pytest.approx(0.5)
    assert np.all(~ps[0])
    assert ps[1, 0] and not ps[1, 1] and not ps[1, 2]


def test_splits_pairwise_disjoint_across_seeds():
    seeds = list(range(42, 52))
    splits = {s: make_disjoint_split(10000, s, 1000, 4000, 5000) for s in seeds}
    report = verify_splits_disjoint(splits, expected_sizes={"tune": 1000, "cal": 4000, "test": 5000})
    assert report["all_splits_pairwise_disjoint"] is True
    assert report["n_seeds"] == 10
    # Different seeds produce distinct test partitions
    assert not np.array_equal(splits[42]["test"], splits[43]["test"])


def test_deterministic_reproducibility():
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(200, 10))
    probs = softmax_np(logits)
    labels = rng.integers(0, 10, size=200)
    sp = make_disjoint_split(200, seed=42, n_tune=60, n_cal=70, n_test=70)

    # Same seed yields bit-exact identical uniforms, tuning, q_hat, and prediction sets
    u1 = sample_uniforms(42, "cal", sp["cal"], pool_size=200)
    u2 = sample_uniforms(42, "cal", sp["cal"], pool_size=200)
    assert np.array_equal(u1, u2)

    grid = [{"lam": 0.01}, {"lam": 0.05}, {"lam": 0.2}]
    p1, _ = tune_hyperparams_inner(
        probs[sp["tune"]], labels[sp["tune"]], sp["tune"], "SAPS", 0.10, 42, grid, 5, pool_size=200
    )
    p2, _ = tune_hyperparams_inner(
        probs[sp["tune"]], labels[sp["tune"]], sp["tune"], "SAPS", 0.10, 42, grid, 5, pool_size=200
    )
    assert p1 == p2

    q1, ps1 = fit_and_predict_split(
        probs[sp["cal"]], labels[sp["cal"]], sp["cal"], probs[sp["test"]], sp["test"],
        "SAPS", 0.10, 42, p1, pool_size=200
    )
    q2, ps2 = fit_and_predict_split(
        probs[sp["cal"]], labels[sp["cal"]], sp["cal"], probs[sp["test"]], sp["test"],
        "SAPS", 0.10, 42, p2, pool_size=200
    )
    assert q1 == q2
    assert np.array_equal(ps1, ps2)

    # True label score consistency
    ts = compute_true_label_scores(probs[sp["cal"]], labels[sp["cal"]], "SAPS", u=u1, lam=p1["lam"])
    sm = compute_score_matrix(probs[sp["cal"]], "SAPS", u=u1, lam=p1["lam"])
    assert np.array_equal(ts, sm[np.arange(len(sp["cal"])), labels[sp["cal"]]])


def test_metrics_edge_cases():
    # Construct 90 samples: 40 of size 1 (all covered -> cov=1.0),
    # 40 of size 2 (28 covered -> cov=0.70), 10 of size 3 (0 covered -> excluded because < 30).
    n, k = 90, 5
    ps = np.zeros((n, k), dtype=bool)
    y = np.zeros(n, dtype=np.int64)
    # Stratum size 1 (rows 0..39): all covered
    ps[:40, 0] = True
    y[:40] = 0
    # Stratum size 2 (rows 40..79): 28 covered, 12 uncovered
    ps[40:80, :2] = True
    y[40:68] = 0
    y[68:80] = 3
    # Stratum size 3 (rows 80..89): count=10 < 30, 0 covered -> must be ignored by min_stratum_size=30
    ps[80:90, :3] = True
    y[80:90] = 4

    assert marginal_coverage(ps, y) == pytest.approx(68 / 90)
    assert average_set_size(ps) == pytest.approx((40 * 1 + 40 * 2 + 10 * 3) / 90)

    ev_max, ev_w, n_strata = escv(ps, y, alpha=0.10, min_stratum_size=30)
    assert n_strata == 2
    assert ev_max == pytest.approx(0.90 - 0.70, abs=1e-12)
    assert ev_w == pytest.approx((40 * 0.0 + 40 * 0.20) / 80, abs=1e-12)

    # SSCV bins: [0-1] has 40 samples (cov=1.0 -> viol=0.0);
    # [2-3] combines 40 size-2 + 10 size-3 = 50 samples (28/50=0.56 -> viol=0.34)
    sv = sscv(ps, y, alpha=0.10, min_stratum_size=30)
    assert sv == pytest.approx(0.90 - 28 / 50, abs=1e-12)

    # Perfect prediction ECE & NLL
    p_perf = np.array([[0.9, 0.1], [0.2, 0.8]])
    y_perf = np.array([0, 1])
    assert expected_calibration_error(p_perf, y_perf, n_bins=15) == pytest.approx(0.15, abs=1e-12)
    assert negative_log_likelihood(p_perf, y_perf) == pytest.approx(-0.5 * (math.log(0.9) + math.log(0.8)), abs=1e-12)

    # WCCG functions return non-negative finite gaps
    wc = wccg_class(ps, y, alpha=0.10, min_group_size=20)
    assert wc >= 0.0
    probs_dummy = np.tile(np.array([0.5, 0.2, 0.1, 0.1, 0.1]), (n, 1))
    wf = wccg_confidence(ps, y, probs_dummy, alpha=0.10, n_bins=3, min_group_size=30)
    assert wf >= 0.0


def test_escv_excludes_empty_stratum_by_default():
    # 40 empty sets (size 0, cov=0.0), 40 size-1 sets (all covered), 40 size-2 sets (34/40=0.85)
    n, k = 120, 5
    ps = np.zeros((n, k), dtype=bool)
    y = np.zeros(n, dtype=np.int64)
    # Empty sets: rows 0..39 (coverage identically 0)
    y[:40] = 0
    # Size-1 sets: rows 40..79 (100% covered)
    ps[40:80, 0] = True
    y[40:80] = 0
    # Size-2 sets: rows 80..119 (34/40 = 0.85 covered -> violation 0.05 at alpha=0.10)
    ps[80:120, :2] = True
    y[80:114] = 0
    y[114:120] = 3

    assert empty_set_rate(ps) == pytest.approx(40 / 120, abs=1e-12)
    # Default exclude_empty=True ignores size-0 stratum so ESCV is NOT saturated to 0.90
    ev_max, ev_w, n_strata = escv(ps, y, alpha=0.10, min_stratum_size=30)
    assert n_strata == 2
    assert ev_max == pytest.approx(0.90 - 0.85, abs=1e-12)
    assert ev_w == pytest.approx((40 * 0.0 + 40 * 0.05) / 80, abs=1e-12)

    # Explicit exclude_empty=False preserves the size-0 stratum saturation (0.90) for audit
    ev_all, _, n_all = escv(ps, y, alpha=0.10, min_stratum_size=30, exclude_empty=False)
    assert n_all == 3
    assert ev_all == pytest.approx(0.90, abs=1e-12)


def test_mea_saps_degeneracy_matches_saps():
    rng = np.random.default_rng(2025)
    probs = softmax_np(rng.normal(size=(250, 20)))
    u = rng.uniform(0.0, 1.0, size=250)
    for lam in [0.005, 0.03, 0.10, 0.30]:
        s_saps = compute_score_matrix(probs, "SAPS", u=u, lam=lam)
        s_mea = compute_score_matrix(
            probs, "MEA-SAPS", u=u, lam=lam, beta=0.0, gamma=0.0, h_mean=0.12, h_std=0.08
        )
        max_diff = float(np.max(np.abs(s_saps - s_mea)))
        assert max_diff < 1e-12


@pytest.mark.parametrize("beta,gamma", [(0.25, 0.0), (0.75, 0.0), (0.0, 0.50), (0.50, 0.75), (0.90, 1.50)])
def test_mea_saps_interval_contiguity_and_monotonicity(beta: float, gamma: float):
    probs = np.array([
        [0.45, 0.35, 0.10, 0.07, 0.03],   # bimodal
        [0.992, 0.003, 0.002, 0.002, 0.001],  # confident
        [0.22, 0.22, 0.20, 0.18, 0.18],   # high-entropy with tie
    ])
    n = probs.shape[0]
    s_u0, o0 = compute_sorted_scores(
        probs, "MEA-SAPS", u=np.zeros(n), lam=0.05, beta=beta, gamma=gamma, h_mean=0.45, h_std=0.25
    )
    s_u1, o1 = compute_sorted_scores(
        probs, "MEA-SAPS", u=np.ones(n), lam=0.05, beta=beta, gamma=gamma, h_mean=0.45, h_std=0.25
    )
    s_um, _ = compute_sorted_scores(
        probs, "MEA-SAPS", u=np.full(n, 0.42), lam=0.05, beta=beta, gamma=gamma, h_mean=0.45, h_std=0.25
    )
    assert np.array_equal(o0, o1)
    assert np.allclose(s_u1[:, :-1], s_u0[:, 1:], atol=1e-12)
    assert np.all(np.diff(s_um, axis=1) >= -1e-12)
    assert np.all(s_u0 <= s_um + 1e-12)
    assert np.all(s_um <= s_u1 + 1e-12)


def test_mea_saps_breaks_singleton_collapse():
    # Overconfident sample (pi_1 = 0.995) vs high-entropy reference h_mean=0.35
    probs = np.array([[0.995, 0.002, 0.001, 0.001, 0.001]])
    u = np.array([0.8])
    lam = 0.02
    q_hat = 1.0 + lam + 0.01  # > 1 + lam, forcing SAPS to output |C(x)| >= 2
    ps_saps = build_prediction_sets(probs, q_hat=q_hat, method="SAPS", u=u, lam=lam)
    ps_mea = build_prediction_sets(
        probs, q_hat=q_hat, method="MEA-SAPS", u=u, lam=lam, beta=0.5, gamma=1.0, h_mean=0.35, h_std=0.10
    )
    assert int(np.sum(ps_saps[0])) >= 2   # SAPS collapses singleton sets
    assert int(np.sum(ps_mea[0])) == 1    # MEA-SAPS restores singleton prediction


def test_inner_min_stratum_scaling_and_tail_fallback():
    from src.conformal.predictor import _fast_escv_nonempty, tune_mea_saps_inner

    # Case: 40 singletons (all covered), 5 size-2 (0 covered), 6 size-3 (0 covered)
    # -> Only 1 exact-size stratum meets inner_min_stratum=10, while pooled |C|>=2 tail has 11 >= 10!
    sizes = np.array([1] * 40 + [2] * 5 + [3] * 6, dtype=np.int64)
    covered = np.array([1.0] * 40 + [0.0] * 11, dtype=np.float64)
    # Without tail fallback: only size-1 stratum counted -> violation 0.0
    assert _fast_escv_nonempty(sizes, covered, target=0.90, min_stratum_size=10, pool_tail_fallback=False) == pytest.approx(0.0)
    # With tail fallback (inner tuning only): pooled tail |C|>=2 has 11 samples, cov=0.0 -> violation 0.90
    assert _fast_escv_nonempty(sizes, covered, target=0.90, min_stratum_size=10, pool_tail_fallback=True) == pytest.approx(0.90)

    # Zero-leakage tuning check: tune_mea_saps_inner runs cleanly with proportional inner_min_stratum
    rng = np.random.default_rng(19)
    probs = softmax_np(rng.normal(size=(200, 10)))
    labels = rng.integers(0, 10, size=200)
    sp = make_disjoint_split(200, seed=42, n_tune=100, n_cal=50, n_test=50)
    bp, hs = tune_mea_saps_inner(
        probs[sp["tune"]], labels[sp["tune"]], sp["tune"],
        alpha=0.10, seed=42, lam_grid=[0.01, 0.05], beta_grid=[0.0, 0.5], gamma_grid=[0.0, 0.5],
        eta=0.5, n_inner_splits=3, pool_size=200, min_stratum_size=30,
    )
    assert "lam" in bp and "beta" in bp and "gamma" in bp
    assert hs[0] >= 0.0 and hs[1] >= 0.0


def test_exact_collapse_threshold_implies_zero_singletons():
    rng = np.random.default_rng(99)
    probs = softmax_np(rng.normal(size=(300, 15)) * 2.0)
    u = rng.uniform(0.0, 1.0, size=300)
    lam, beta, gamma = 0.05, 0.5, 0.75
    h_mean, h_std = 0.12, 0.09
    z_max = float(np.clip(h_mean / (h_std + 1e-6), -3.0, 3.0))
    phi_max = float(np.exp(gamma * z_max))
    q_hat = 1.0 + lam * phi_max + 1e-6  # strictly above exact collapse threshold

    ps_mea = build_prediction_sets(
        probs, q_hat=q_hat, method="MEA-SAPS", u=u,
        lam=lam, beta=beta, gamma=gamma, h_mean=h_mean, h_std=h_std,
    )
    assert float(np.mean(np.sum(ps_mea, axis=1) == 1)) == 0.0

    ps_saps = build_prediction_sets(probs, q_hat=1.0 + lam + 1e-6, method="SAPS", u=u, lam=lam)
    assert float(np.mean(np.sum(ps_saps, axis=1) == 1)) == 0.0


def test_entmax15_simplex_sparsity_and_rank_invariance():
    from src.conformal.scores import entmax15_np

    logits = np.array([
        [10.0, 0.0, -5.0, -10.0],    # sharp -> exact sparse [1, 0, 0, 0]
        [2.0, 1.5, -0.5, -3.0],      # partial sparsity
        [0.0, 0.0, 0.0, 0.0],        # uniform -> [0.25]*4
        [1.0, 1.0 + 1e-6, 0.9, -5.0],
    ])
    p = entmax15_np(logits)
    assert np.all(p >= 0.0)
    assert np.allclose(np.sum(p, axis=1), 1.0, atol=1e-10)
    # Exact sparsity on sharp row
    assert p[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert np.all(p[0, 1:] == 0.0)
    # Exact shift invariance
    assert np.allclose(p, entmax15_np(logits + 123.45), atol=1e-12)
    # Weak order preservation: higher logit -> >= entmax probability
    order = np.argsort(-logits, axis=1, kind="mergesort")
    sorted_p = np.take_along_axis(p, order, axis=1)
    assert np.all(np.diff(sorted_p, axis=1) <= 1e-12)
    # Uniform row exact
    assert np.allclose(p[2], 0.25, atol=1e-12)


def test_confts_rank_and_accuracy_invariance():
    from src.conformal.scores import sort_probs_descending

    rng = np.random.default_rng(101)
    logits = rng.normal(size=(200, 100)) * 2.0
    labels = rng.integers(0, 100, size=200)
    _, base_order = sort_probs_descending(softmax_np(logits))
    base_top1 = float(np.mean(base_order[:, 0] == labels))
    base_top5 = float(np.mean(np.any(base_order[:, :5] == labels[:, None], axis=1)))
    for t in [0.5, 0.75, 1.25, 2.0, 3.0]:
        _, ord_t = sort_probs_descending(softmax_np(logits / t))
        assert np.array_equal(base_order[:, :10], ord_t[:, :10])
        assert float(np.mean(ord_t[:, 0] == labels)) == pytest.approx(base_top1)
        assert float(np.mean(np.any(ord_t[:, :5] == labels[:, None], axis=1))) == pytest.approx(base_top5)


def test_rc_saps_restores_highconf_singletons():
    from src.conformal.scores import compute_rc_mea_saps_sorted_scores, unsort_scores

    # Ultra-confident sample pi_1=0.999 vs reference median R_ref=0.05
    probs = np.array([[0.999, 0.0004, 0.0003, 0.0002, 0.0001]])
    u = np.array([0.8])
    lam = 0.02
    q_hat = 1.0 + lam + 0.02  # forces SAPS to output |C(x)| >= 2
    ps_saps = build_prediction_sets(probs, q_hat=q_hat, method="SAPS", u=u, lam=lam)
    sc_rc, ord_rc = compute_rc_mea_saps_sorted_scores(
        probs, u=u, lam=lam, kappa=1.0, beta=0.0, gamma=0.0, r_ref=0.05
    )
    ps_rc = unsort_scores(sc_rc, ord_rc) <= q_hat
    assert int(np.sum(ps_saps[0])) >= 2
    assert int(np.sum(ps_rc[0])) == 1


def test_rc_mea_saps_degeneracy_matches_saps():
    from src.conformal.scores import compute_rc_mea_saps_sorted_scores, unsort_scores

    rng = np.random.default_rng(77)
    probs = softmax_np(rng.normal(size=(200, 20)))
    u = rng.uniform(0.0, 1.0, size=200)
    for lam in [0.005, 0.02, 0.10, 0.30]:
        s_saps = compute_score_matrix(probs, "SAPS", u=u, lam=lam)
        sc_rc, ord_rc = compute_rc_mea_saps_sorted_scores(
            probs, u=u, lam=lam, kappa=0.0, beta=0.0, gamma=0.0, r_ref=0.08, h_mean=0.15, h_std=0.10
        )
        s_rc = unsort_scores(sc_rc, ord_rc)
        assert float(np.max(np.abs(s_saps - s_rc))) < 1e-12


def test_clustered_saps_cluster_coverage():
    from src.conformal.advanced_methods import fit_predict_clustered_saps

    rng = np.random.default_rng(2026)
    n, k = 3000, 8
    logits = rng.normal(size=(n, k)) * 1.5
    probs = softmax_np(logits)
    # Sample ground-truth labels from probabilities so classes have distinct difficulty
    labels = np.array([rng.choice(k, p=probs[i]) for i in range(n)], dtype=np.int64)
    sp = make_disjoint_split(n, seed=42, n_tune=500, n_cal=1200, n_test=1300)
    q_hats, ps, cluster_of, _ = fit_predict_clustered_saps(
        probs[sp["tune"]], labels[sp["tune"]], sp["tune"],
        probs[sp["cal"]], labels[sp["cal"]], sp["cal"],
        probs[sp["test"]], sp["test"],
        alpha=0.10, seed=42, lam_grid=[0.01, 0.05, 0.10],
        n_clusters=2, min_class_count=5, n_inner_splits=3, pool_size=n,
    )
    assert len(q_hats) == 2
    y_test = labels[sp["test"]]
    test_clusters = cluster_of[y_test]
    cov_flags = ps[np.arange(len(y_test)), y_test].astype(np.float64)
    for gid in range(2):
        c_cov = float(np.mean(cov_flags[test_clusters == gid]))
        assert c_cov >= 0.85  # finite-sample Mondrian cluster coverage


def test_compute_extra_metrics_raw_reference_and_partition_invariant():
    from src.experiments.run_round4_multi_route import compute_extra_metrics

    # Raw probs has 4 samples with p1 > 0.99; scaled probs would shrink all below 0.99!
    p_raw = np.array([
        [0.995, 0.003, 0.002],  # size 0 (empty)
        [0.992, 0.005, 0.003],  # size 1 (singleton)
        [0.996, 0.002, 0.002],  # size 2 (>=2)
        [0.991, 0.006, 0.003],  # size 1 (singleton)
        [0.60, 0.25, 0.15],     # not high-conf
    ])
    ps = np.array([
        [False, False, False],
        [True, False, False],
        [True, True, False],
        [True, False, False],
        [True, True, False],
    ])
    y = np.array([0, 0, 0, 0, 0])
    met = compute_extra_metrics(ps, p_raw, y, alpha=0.10, min_stratum=30)
    assert met["highconf_singleton_rate"] == pytest.approx(0.5, abs=1e-12)
    assert met["highconf_forced_ge2"] == pytest.approx(0.25, abs=1e-12)
    assert abs(met["highconf_singleton_rate"] + met["highconf_forced_ge2"] + 0.25 - 1.0) < 1e-12


def test_large_vocab_solver_exact_parity_with_dense():
    """Verify exact < 1e-12 parity between rank-space CUDA solver and dense NumPy
    implementations across ALL 9 Round 05 methods on synthetic (N=300, K=250) logits.
    """
    import torch
    from src.conformal.advanced_methods import (
        fit_predict_rc_mea_saps,
        tune_confts_saps_inner,
        tune_rc_mea_saps_inner,
    )
    from src.conformal.large_vocab_solver import fit_and_predict_method_rank
    from src.conformal.predictor import tune_mea_saps_inner
    from src.evaluation.metrics import escv as dense_escv

    rng = np.random.default_rng(202605)
    n, k = 300, 250
    logits = rng.normal(size=(n, k)).astype(np.float64) * 1.8
    probs = softmax_np(logits)
    labels = np.array([rng.choice(k, p=probs[i]) for i in range(n)], dtype=np.int64)

    # Pre-sort descending with exact stable ascending tie-breaking
    z_t = torch.from_numpy(logits)
    s_vals, s_idx = torch.sort(z_t, dim=-1, descending=True, stable=True)
    true_rank0 = torch.argmax((s_idx == torch.from_numpy(labels)[:, None]).to(torch.int8), dim=1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_vals_d = s_vals.to(device=dev, dtype=torch.float64)
    tr_d = true_rank0.to(device=dev, dtype=torch.long)

    sp = make_disjoint_split(n, seed=42, n_tune=100, n_cal=100, n_test=100)
    it, ic, ite = sp["tune"], sp["cal"], sp["test"]
    alpha = 0.10
    min_stratum = 10

    grids = {
        "raps_k_reg": [1, 5],
        "raps_lam": [0.01, 0.05],
        "lam": [0.01, 0.05, 0.10],
        "kappa": [0.0, 0.5],
        "beta": [0.0, 0.5],
        "gamma": [0.0, 0.5],
        "confts_temp": [0.75, 1.0, 1.5],
    }

    methods = [
        "LAC", "APS", "RAPS", "SAPS", "MEA-SAPS(eta=0.5)",
        "RC-SAPS", "RC-MEA-SAPS", "ConfTS-SAPS", "ConfTS-RC-MEA-SAPS",
    ]
    for m in methods:
        # Rank-space solver
        r_out = fit_and_predict_method_rank(
            method=m, sorted_logits=s_vals_d, true_rank0=tr_d,
            tune_idx=it, cal_idx=ic, test_idx=ite, alpha=alpha, seed=42,
            grids=grids, pool_size=n, n_inner_splits=3, min_stratum_size=min_stratum,
            chunk_size=64,
        )
        # Dense NumPy reference
        if m == "LAC":
            q_d, ps_d = fit_and_predict_split(probs[ic], labels[ic], ic, probs[ite], ite, "LAC", alpha, 42, {}, pool_size=n)
        elif m == "APS":
            q_d, ps_d = fit_and_predict_split(probs[ic], labels[ic], ic, probs[ite], ite, "APS", alpha, 42, {}, pool_size=n)
        elif m == "RAPS":
            rg = [{"k_reg": kr, "lam": lv} for kr in grids["raps_k_reg"] for lv in grids["raps_lam"]]
            bp, _ = tune_hyperparams_inner(probs[it], labels[it], it, "RAPS", alpha, 42, rg, 3, pool_size=n)
            q_d, ps_d = fit_and_predict_split(probs[ic], labels[ic], ic, probs[ite], ite, "RAPS", alpha, 42, bp, pool_size=n)
        elif m == "SAPS":
            sg = [{"lam": lv} for lv in grids["lam"]]
            bp, _ = tune_hyperparams_inner(probs[it], labels[it], it, "SAPS", alpha, 42, sg, 3, pool_size=n)
            q_d, ps_d = fit_and_predict_split(probs[ic], labels[ic], ic, probs[ite], ite, "SAPS", alpha, 42, bp, pool_size=n)
        elif m == "MEA-SAPS(eta=0.5)":
            bp, hs = tune_mea_saps_inner(
                probs[it], labels[it], it, alpha, 42,
                grids["lam"], grids["beta"], grids["gamma"], eta=0.5,
                n_inner_splits=3, pool_size=n, min_stratum_size=min_stratum,
            )
            q_d, ps_d = fit_and_predict_split(
                probs[ic], labels[ic], ic, probs[ite], ite, "MEA-SAPS", alpha, 42, bp, pool_size=n, h_stats_tune=hs
            )
        elif m == "RC-SAPS":
            bp, rr, hs = tune_rc_mea_saps_inner(
                probs[it], labels[it], it, alpha, 42,
                grids["lam"], grids["kappa"], [0.0], [0.0], eta=0.5,
                n_inner_splits=3, pool_size=n, min_stratum_size=min_stratum,
            )
            q_d, ps_d = fit_predict_rc_mea_saps(probs[ic], labels[ic], ic, probs[ite], ite, alpha, 42, bp, rr, hs, pool_size=n)
        elif m == "RC-MEA-SAPS":
            bp, rr, hs = tune_rc_mea_saps_inner(
                probs[it], labels[it], it, alpha, 42,
                grids["lam"], grids["kappa"], grids["beta"], grids["gamma"], eta=0.5,
                n_inner_splits=3, pool_size=n, min_stratum_size=min_stratum, staged=True,
            )
            q_d, ps_d = fit_predict_rc_mea_saps(probs[ic], labels[ic], ic, probs[ite], ite, alpha, 42, bp, rr, hs, pool_size=n)
        elif m == "ConfTS-SAPS":
            bp_ct = tune_confts_saps_inner(
                logits[it], labels[it], it, alpha, 42, grids["confts_temp"], grids["lam"], 3, pool_size=n
            )
            t_s = bp_ct["temperature"]
            q_d, ps_d = fit_and_predict_split(
                softmax_np(logits[ic] / t_s), labels[ic], ic, softmax_np(logits[ite] / t_s), ite,
                "SAPS", alpha, 42, {"lam": bp_ct["lam"]}, pool_size=n,
            )
        elif m == "ConfTS-RC-MEA-SAPS":
            bp_ct = tune_confts_saps_inner(
                logits[it], labels[it], it, alpha, 42, grids["confts_temp"], grids["lam"], 3, pool_size=n
            )
            t_s = bp_ct["temperature"]
            bp, rr, hs = tune_rc_mea_saps_inner(
                softmax_np(logits[it] / t_s), labels[it], it, alpha, 42,
                grids["lam"], grids["kappa"], grids["beta"], grids["gamma"], eta=0.5,
                n_inner_splits=3, pool_size=n, min_stratum_size=min_stratum, staged=True,
            )
            q_d, ps_d = fit_predict_rc_mea_saps(
                softmax_np(logits[ic] / t_s), labels[ic], ic, softmax_np(logits[ite] / t_s), ite,
                alpha, 42, bp, rr, hs, pool_size=n,
            )
        else:
            raise AssertionError(m)

        sizes_d = np.sum(ps_d, axis=1)
        cov_d = ps_d[np.arange(len(ite)), labels[ite]]
        apss_d = float(np.mean(sizes_d))
        escv_d, _, _ = dense_escv(ps_d, labels[ite], alpha=alpha, min_stratum_size=min_stratum)

        from src.conformal.large_vocab_solver import evaluate_metrics_from_rank_outputs
        met_r = evaluate_metrics_from_rank_outputs(
            r_out["sizes"], r_out["covered"], np.max(probs[ite], axis=1), alpha, min_stratum, vocab_size=k
        )
        assert abs(r_out["q_hat"] - q_d) < 1e-12, f"{m} q_hat diff: {abs(r_out['q_hat'] - q_d)}"
        assert np.array_equal(r_out["sizes"], sizes_d), f"{m} sizes mismatch!"
        assert np.array_equal(r_out["covered"], cov_d), f"{m} covered mismatch!"
        assert abs(met_r["apss"] - apss_d) < 1e-12, f"{m} apss diff"
        assert abs(met_r["escv"] - escv_d) < 1e-12, f"{m} escv diff"





