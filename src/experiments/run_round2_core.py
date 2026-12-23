"""Round 02 Core Experiments: Degeneracy Check, SAPS Bottleneck Diagnosis,
MEA-SAPS Main Comparison, Component Ablation, and Paired Wilcoxon Tests.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conformal.predictor import (
    fit_and_predict_split,
    make_disjoint_split,
    tune_hyperparams_inner,
    tune_mea_saps_inner,
    verify_splits_disjoint,
)
from src.conformal.scores import (
    compute_score_matrix,
    normalized_entropy_per_sample,
    softmax_np,
    sort_probs_descending,
)
from src.data.vision_loader import load_cached_logits
from src.evaluation.metrics import evaluate_prediction_sets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Paired two-sided Wilcoxon signed-rank test handling all-zero differences cleanly."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.allclose(diff, 0.0, atol=1e-15):
        return 0.0, 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not np.isfinite(pval):
        pval = 1.0
    return stat, pval


def run_degeneracy_check(logits_dir: Path, raw_dir: Path) -> dict[str, Any]:
    """Verify MEA-SAPS(beta=0, gamma=0) matches SAPS identically on real CIFAR-100 logits."""
    logits, _, _ = load_cached_logits(logits_dir / "cifar100_resnet56.npz")
    probs = softmax_np(logits[:2000])
    rng = np.random.default_rng(2026)
    u = rng.uniform(0.0, 1.0, size=probs.shape[0])
    max_diff = 0.0
    per_lam: dict[str, float] = {}
    for lam in [0.005, 0.02, 0.05, 0.10, 0.30]:
        s_saps = compute_score_matrix(probs, "SAPS", u=u, lam=lam)
        s_mea = compute_score_matrix(
            probs, "MEA-SAPS", u=u, lam=lam, beta=0.0, gamma=0.0, h_mean=0.09, h_std=0.11
        )
        d = float(np.max(np.abs(s_saps - s_mea)))
        per_lam[str(lam)] = d
        if d > max_diff:
            max_diff = d
    report = {
        "dataset": "cifar100",
        "model": "resnet56",
        "n_samples": int(probs.shape[0]),
        "beta": 0.0,
        "gamma": 0.0,
        "max_abs_score_diff": max_diff,
        "per_lam_max_abs_diff": per_lam,
        "passed_1e_7": bool(max_diff < 1e-7),
    }
    out_p = raw_dir / "degeneracy_check.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if max_diff >= 1e-7:
        raise RuntimeError(f"Degeneracy check FAILED: max_abs_score_diff={max_diff}")
    logger.info("Degeneracy check PASSED: max_abs_score_diff=%.3e", max_diff)
    return report


def stratum_metrics(
    pred_sets: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    n_sub = int(np.sum(mask))
    if n_sub == 0:
        return {"n": 0.0, "cov": float("nan"), "gap": float("nan"), "apss": float("nan"), "singleton_rate": float("nan")}
    ps_s = pred_sets[mask]
    y_s = labels[mask]
    sizes = np.sum(ps_s, axis=1)
    cov = float(np.mean(ps_s[np.arange(n_sub), y_s]))
    gap = float((1.0 - alpha) - cov)
    return {
        "n": float(n_sub),
        "cov": cov,
        "gap": gap,
        "apss": float(np.mean(sizes)),
        "singleton_rate": float(np.mean(sizes == 1)),
    }


def aggregate_summary(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    agg_dict = {mc: ["mean", "std"] for mc in metric_cols}
    out = df.groupby(group_cols, as_index=False, sort=False).agg(agg_dict)
    flat_cols = []
    for col in out.columns:
        if isinstance(col, tuple):
            flat_cols.append(col[0] if col[1] == "" else f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(str(col))
    out.columns = flat_cols
    cnts = df.groupby(group_cols, as_index=False, sort=False)["seed"].count().rename(columns={"seed": "n_seeds"})
    return out.merge(cnts, on=group_cols, how="left")


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    logits_dir = PROJECT_ROOT / "data" / "cached_logits"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    raw_dir = PROJECT_ROOT / "results" / "raw_runs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    run_degeneracy_check(logits_dir, raw_dir)

    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    alphas: list[float] = [0.05, 0.10]
    n_tune = int(cfg["splits"]["n_tune"])
    n_cal = int(cfg["splits"]["n_cal"])
    n_test = int(cfg["splits"]["n_test"])
    pool_size = int(cfg["splits"]["vision_pool_size"])
    n_inner_splits = int(cfg["splits"]["inner_tune_splits"])
    min_stratum = int(cfg["splits"]["escv_min_stratum_size"])

    splits_by_seed = {
        s: make_disjoint_split(pool_size, s, n_tune=n_tune, n_cal=n_cal, n_test=n_test)
        for s in seeds
    }
    split_report = verify_splits_disjoint(
        splits_by_seed, expected_sizes={"tune": n_tune, "cal": n_cal, "test": n_test}
    )
    (raw_dir / "split_integrity_check.json").write_text(
        json.dumps(split_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not split_report["all_splits_pairwise_disjoint"]:
        raise RuntimeError("Split integrity check failed!")

    hg = cfg["hyperparameter_grids"]
    raps_grid = [{"k_reg": int(k), "lam": float(l)} for k in hg["raps"]["k_reg"] for l in hg["raps"]["lam"]]
    saps_grid = [{"lam": float(l)} for l in hg["saps"]["lam"]]
    mea_lam_grid = [float(l) for l in hg["mea_saps"]["lam"]]
    mea_beta_grid = [float(b) for b in hg["mea_saps"]["beta"]]
    mea_gamma_grid = [float(g) for g in hg["mea_saps"]["gamma"]]
    margin_only_betas = [b for b in mea_beta_grid if b > 0.0]
    entropy_only_gammas = [g for g in mea_gamma_grid if g > 0.0]

    main_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    for ds_name, ds_cfg in cfg["vision_benchmarks"].items():
        ds_key = ds_name.lower()
        for model_cfg in ds_cfg["models"]:
            m_key = model_cfg["key"]
            disp = model_cfg["display_name"]
            logits, labels, _ = load_cached_logits(logits_dir / f"{ds_key}_{m_key}.npz")
            probs = softmax_np(logits)
            h_norm_all = normalized_entropy_per_sample(probs)
            sp_all, _ = sort_probs_descending(probs)
            p1_all = sp_all[:, 0]
            p2_all = sp_all[:, 1]
            m12_all = p1_all - p2_all
            bimodal_all = (m12_all < 0.15) & ((p1_all + p2_all) > 0.70)
            highconf_all = p1_all > 0.99

            t_m = time.perf_counter()
            for alpha in alphas:
                for seed in seeds:
                    sp = splits_by_seed[seed]
                    idx_tune, idx_cal, idx_test = sp["tune"], sp["cal"], sp["test"]
                    p_tune, y_tune = probs[idx_tune], labels[idx_tune]
                    p_cal, y_cal = probs[idx_cal], labels[idx_cal]
                    p_test, y_test = probs[idx_test], labels[idx_test]

                    # Masks on D_test for subgroup diagnostics
                    h_test = h_norm_all[idx_test]
                    # Entropy quintiles using rank ordering so ties never collapse bins
                    q_order = np.argsort(h_test, kind="mergesort")
                    q_groups = np.array_split(q_order, 5)
                    q_masks = []
                    for grp in q_groups:
                        mk = np.zeros(len(idx_test), dtype=bool)
                        mk[grp] = True
                        q_masks.append(mk)
                    bm_mask = bimodal_all[idx_test]
                    hi_ent_mask = q_masks[4]
                    hc_mask = highconf_all[idx_test]

                    # 1. Baselines: LAC, APS, RAPS, SAPS
                    baseline_specs = [
                        ("LAC", []),
                        ("APS", []),
                        ("RAPS", raps_grid),
                        ("SAPS", saps_grid),
                    ]
                    for m_name, grid in baseline_specs:
                        bp, _ = tune_hyperparams_inner(
                            p_tune, y_tune, idx_tune, m_name, alpha, seed, grid, n_inner_splits, pool_size
                        )
                        q_hat, ps = fit_and_predict_split(
                            p_cal, y_cal, idx_cal, p_test, idx_test, m_name, alpha, seed, bp, pool_size
                        )
                        met = evaluate_prediction_sets(ps, y_test, p_test, alpha, min_stratum)
                        bm_m = stratum_metrics(ps, y_test, bm_mask, alpha)
                        he_m = stratum_metrics(ps, y_test, hi_ent_mask, alpha)
                        hc_m = stratum_metrics(ps, y_test, hc_mask, alpha)
                        sizes_t = np.sum(ps, axis=1)
                        lam_v = float(bp.get("lam", np.nan))
                        collapse_thresh = (1.0 + lam_v) if np.isfinite(lam_v) else float("inf")
                        q_collapse = float(q_hat > collapse_thresh) if m_name == "SAPS" else 0.0
                        if m_name == "SAPS" and q_collapse == 1.0:
                            assert float(np.mean(sizes_t == 1)) == 0.0, (
                                f"Exact SAPS collapse violated: q_hat={q_hat} > {collapse_thresh} "
                                f"yet singleton_rate={np.mean(sizes_t == 1)}"
                            )
                        main_rows.append({
                            "dataset": ds_key, "model_key": m_key, "display_name": disp,
                            "alpha": alpha, "seed": seed, "method": m_name,
                            "best_lam": lam_v, "best_k_reg": int(bp.get("k_reg", -1)),
                            "best_beta": 0.0, "best_gamma": 0.0,
                            "q_hat": float(q_hat),
                            "collapse_thresh": collapse_thresh if np.isfinite(collapse_thresh) else 0.0,
                            "q_gt_collapse_thresh": q_collapse,
                            "q_gt_1_plus_lam": float(q_hat > 1.0 + lam_v) if np.isfinite(lam_v) else 0.0,
                            "singleton_rate": float(np.mean(sizes_t == 1)),
                            "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            "highconf_singleton_rate": hc_m["singleton_rate"] if np.isfinite(hc_m["singleton_rate"]) else 0.0,
                            "bimodal_cov": bm_m["cov"] if np.isfinite(bm_m["cov"]) else 0.0,
                            "bimodal_gap": bm_m["gap"] if np.isfinite(bm_m["gap"]) else 0.0,
                            "bimodal_apss": bm_m["apss"] if np.isfinite(bm_m["apss"]) else 0.0,
                            "high_ent_cov": he_m["cov"],
                            "high_ent_gap": he_m["gap"],
                            "high_ent_apss": he_m["apss"],
                            **met,
                        })
                        if ds_key == "cifar100" and np.isclose(alpha, 0.10) and m_name in ("APS", "SAPS"):
                            for qi, qm in enumerate(q_masks, start=1):
                                sm = stratum_metrics(ps, y_test, qm, alpha)
                                diag_rows.append({
                                    "model_key": m_key, "display_name": disp, "seed": seed,
                                    "method": m_name, "stratum": f"Entropy_Q{qi}",
                                    "n": sm["n"], "coverage": sm["cov"], "cov_gap": sm["gap"],
                                    "apss": sm["apss"], "singleton_rate": sm["singleton_rate"],
                                    "wccg_conf": met["wccg_conf"],
                                    "q_gt_collapse_thresh": q_collapse,
                                    "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                                })
                            diag_rows.append({
                                "model_key": m_key, "display_name": disp, "seed": seed,
                                "method": m_name, "stratum": "Bimodal_Subset",
                                "n": bm_m["n"], "coverage": bm_m["cov"], "cov_gap": bm_m["gap"],
                                "apss": bm_m["apss"], "singleton_rate": bm_m["singleton_rate"],
                                "wccg_conf": met["wccg_conf"],
                                "q_gt_collapse_thresh": q_collapse,
                                "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            })
                            diag_rows.append({
                                "model_key": m_key, "display_name": disp, "seed": seed,
                                "method": m_name, "stratum": "HighConf_p1_gt_099",
                                "n": hc_m["n"], "coverage": hc_m["cov"], "cov_gap": hc_m["gap"],
                                "apss": hc_m["apss"], "singleton_rate": hc_m["singleton_rate"],
                                "wccg_conf": met["wccg_conf"],
                                "q_gt_collapse_thresh": q_collapse,
                                "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            })

                    # 2. MEA-SAPS Full variants (both datasets) + Ablations (CIFAR-100)
                    mea_specs = [
                        ("MEA-SAPS(eta=0.0)", mea_beta_grid, mea_gamma_grid, 0.0),
                        ("MEA-SAPS(eta=0.5)", mea_beta_grid, mea_gamma_grid, 0.5),
                    ]
                    if ds_key == "cifar100":
                        mea_specs.extend([
                            ("MEA-SAPS(Margin-only)", margin_only_betas, [0.0], 0.0),
                            ("MEA-SAPS(Entropy-only)", [0.0], entropy_only_gammas, 0.0),
                        ])

                    for m_name, bg, gg, eta_val in mea_specs:
                        bp, h_stats_tune = tune_mea_saps_inner(
                            probs_tune=p_tune, labels_tune=y_tune, tune_indices=idx_tune,
                            alpha=alpha, seed=seed,
                            lam_grid=mea_lam_grid, beta_grid=bg, gamma_grid=gg,
                            eta=eta_val, n_inner_splits=n_inner_splits,
                            pool_size=pool_size, min_stratum_size=min_stratum,
                        )
                        q_hat, ps = fit_and_predict_split(
                            probs_cal=p_cal, labels_cal=y_cal, cal_indices=idx_cal,
                            probs_test=p_test, test_indices=idx_test,
                            method="MEA-SAPS", alpha=alpha, seed=seed, params=bp,
                            pool_size=pool_size, h_stats_tune=h_stats_tune,
                        )
                        met = evaluate_prediction_sets(ps, y_test, p_test, alpha, min_stratum)
                        bm_m = stratum_metrics(ps, y_test, bm_mask, alpha)
                        he_m = stratum_metrics(ps, y_test, hi_ent_mask, alpha)
                        hc_m = stratum_metrics(ps, y_test, hc_mask, alpha)
                        sizes_t = np.sum(ps, axis=1)
                        lam_v = float(bp.get("lam", np.nan))
                        gam_v = float(bp["gamma"])
                        hm_t, hs_t = h_stats_tune
                        z_max = float(np.clip(hm_t / (hs_t + 1e-6), -3.0, 3.0))
                        phi_max = float(np.exp(gam_v * z_max))
                        collapse_thresh = 1.0 + lam_v * phi_max
                        q_collapse = float(q_hat > collapse_thresh)
                        if q_collapse == 1.0:
                            assert float(np.mean(sizes_t == 1)) == 0.0, (
                                f"Exact MEA-SAPS collapse violated: q_hat={q_hat} > {collapse_thresh} "
                                f"yet singleton_rate={np.mean(sizes_t == 1)}"
                            )
                        main_rows.append({
                            "dataset": ds_key, "model_key": m_key, "display_name": disp,
                            "alpha": alpha, "seed": seed, "method": m_name,
                            "best_lam": lam_v, "best_k_reg": -1,
                            "best_beta": float(bp["beta"]), "best_gamma": gam_v,
                            "q_hat": float(q_hat),
                            "collapse_thresh": collapse_thresh,
                            "q_gt_collapse_thresh": q_collapse,
                            "q_gt_1_plus_lam": float(q_hat > 1.0 + lam_v),
                            "singleton_rate": float(np.mean(sizes_t == 1)),
                            "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            "highconf_singleton_rate": hc_m["singleton_rate"] if np.isfinite(hc_m["singleton_rate"]) else 0.0,
                            "bimodal_cov": bm_m["cov"] if np.isfinite(bm_m["cov"]) else 0.0,
                            "bimodal_gap": bm_m["gap"] if np.isfinite(bm_m["gap"]) else 0.0,
                            "bimodal_apss": bm_m["apss"] if np.isfinite(bm_m["apss"]) else 0.0,
                            "high_ent_cov": he_m["cov"],
                            "high_ent_gap": he_m["gap"],
                            "high_ent_apss": he_m["apss"],
                            **met,
                        })
                        if ds_key == "cifar100" and np.isclose(alpha, 0.10) and m_name in ("MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"):
                            for qi, qm in enumerate(q_masks, start=1):
                                sm = stratum_metrics(ps, y_test, qm, alpha)
                                diag_rows.append({
                                    "model_key": m_key, "display_name": disp, "seed": seed,
                                    "method": m_name, "stratum": f"Entropy_Q{qi}",
                                    "n": sm["n"], "coverage": sm["cov"], "cov_gap": sm["gap"],
                                    "apss": sm["apss"], "singleton_rate": sm["singleton_rate"],
                                    "wccg_conf": met["wccg_conf"],
                                    "q_gt_collapse_thresh": q_collapse,
                                    "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                                })
                            diag_rows.append({
                                "model_key": m_key, "display_name": disp, "seed": seed,
                                "method": m_name, "stratum": "Bimodal_Subset",
                                "n": bm_m["n"], "coverage": bm_m["cov"], "cov_gap": bm_m["gap"],
                                "apss": bm_m["apss"], "singleton_rate": bm_m["singleton_rate"],
                                "wccg_conf": met["wccg_conf"],
                                "q_gt_collapse_thresh": q_collapse,
                                "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            })
                            diag_rows.append({
                                "model_key": m_key, "display_name": disp, "seed": seed,
                                "method": m_name, "stratum": "HighConf_p1_gt_099",
                                "n": hc_m["n"], "coverage": hc_m["cov"], "cov_gap": hc_m["gap"],
                                "apss": hc_m["apss"], "singleton_rate": hc_m["singleton_rate"],
                                "wccg_conf": met["wccg_conf"],
                                "q_gt_collapse_thresh": q_collapse,
                                "highconf_forced_ge2": float(np.mean(sizes_t[hc_mask] >= 2)) if np.any(hc_mask) else 0.0,
                            })

            logger.info("Finished %s / %s in %.2fs", ds_key, disp, time.perf_counter() - t_m)

    df_raw = pd.DataFrame(main_rows)
    df_raw.to_csv(raw_dir / "round2_per_seed.csv", index=False, encoding="utf-8")

    # Save main comparison table
    main_methods = ["LAC", "APS", "RAPS", "SAPS", "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"]
    metric_cols = [
        "coverage", "apss", "empty_rate", "escv", "escv_weighted", "escv_including_empty",
        "sscv", "wccg_class", "wccg_conf", "q_hat", "collapse_thresh", "q_gt_collapse_thresh",
        "q_gt_1_plus_lam", "singleton_rate",
        "highconf_forced_ge2", "highconf_singleton_rate", "bimodal_cov", "bimodal_gap",
        "bimodal_apss", "high_ent_cov", "high_ent_gap", "high_ent_apss",
    ]
    df_main_raw = df_raw[df_raw["method"].isin(main_methods)].copy()
    df_main_sum = aggregate_summary(
        df_main_raw, ["dataset", "model_key", "display_name", "alpha", "method"], metric_cols
    )
    df_main_sum.to_csv(tables_dir / "mea_saps_main_comparison.csv", index=False, encoding="utf-8")

    # Save ablation table (CIFAR-100)
    abl_methods = [
        "SAPS", "MEA-SAPS(Margin-only)", "MEA-SAPS(Entropy-only)",
        "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)",
    ]
    df_abl_raw = df_raw[(df_raw["dataset"] == "cifar100") & (df_raw["method"].isin(abl_methods))].copy()
    df_abl_sum = aggregate_summary(
        df_abl_raw, ["dataset", "model_key", "display_name", "alpha", "method"], metric_cols
    )
    df_abl_sum.to_csv(tables_dir / "mea_saps_ablation.csv", index=False, encoding="utf-8")

    # Save bottleneck diagnosis table
    df_diag_raw = pd.DataFrame(diag_rows)
    diag_sum = aggregate_summary(
        df_diag_raw,
        ["model_key", "display_name", "method", "stratum"],
        ["n", "coverage", "cov_gap", "apss", "singleton_rate", "wccg_conf", "q_gt_collapse_thresh", "highconf_forced_ge2"],
    )
    diag_sum.to_csv(tables_dir / "saps_bottleneck_diagnosis.csv", index=False, encoding="utf-8")

    # Paired Wilcoxon signed-rank tests (10 seeds)
    wil_rows: list[dict[str, Any]] = []
    for ds_key in ["cifar100", "cifar10"]:
        sub_ds = df_raw[df_raw["dataset"] == ds_key]
        for m_key in sub_ds["model_key"].unique():
            sub_m = sub_ds[sub_ds["model_key"] == m_key]
            disp = str(sub_m["display_name"].iloc[0])
            for alpha in alphas:
                sub_a = sub_m[np.isclose(sub_m["alpha"], alpha)]
                for cand in ["MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"]:
                    sc = sub_a[sub_a["method"] == cand].sort_values("seed")
                    for base in ["SAPS", "RAPS", "APS"]:
                        sb = sub_a[sub_a["method"] == base].sort_values("seed")
                        for metric in ["apss", "escv", "sscv", "wccg_conf"]:
                            xc = sc[metric].to_numpy(dtype=np.float64)
                            xb = sb[metric].to_numpy(dtype=np.float64)
                            stat, pval = safe_wilcoxon(xc, xb)
                            diff_mean = float(np.mean(xc - xb))
                            wil_rows.append({
                                "dataset": ds_key, "model_key": m_key, "display_name": disp,
                                "alpha": alpha, "candidate": cand, "baseline": base,
                                "metric": metric, "cand_mean": float(np.mean(xc)),
                                "base_mean": float(np.mean(xb)), "diff_mean": diff_mean,
                                "pct_change": float(diff_mean / (np.mean(xb) + 1e-12) * 100.0),
                                "wilcoxon_stat": stat, "p_value": pval,
                                "significant_005": bool(pval < 0.05),
                            })
    df_wil = pd.DataFrame(wil_rows)
    df_wil.to_csv(tables_dir / "mea_saps_wilcoxon_tests.csv", index=False, encoding="utf-8")

    # Headline print
    print("\n=== CIFAR-100 @ alpha=0.10 Main Comparison (4-model mean) ===")
    c100_10 = df_main_sum[(df_main_sum["dataset"] == "cifar100") & (np.isclose(df_main_sum["alpha"], 0.10))]
    for meth in main_methods:
        s = c100_10[c100_10["method"] == meth]
        print(
            f"{meth:20s} | Cov={s['coverage_mean'].mean():.4f} | "
            f"APSS={s['apss_mean'].mean():.3f} | ESCV={s['escv_mean'].mean():.4f} | "
            f"SSCV={s['sscv_mean'].mean():.4f} | WCCG={s['wccg_conf_mean'].mean():.4f} | "
            f"Empty={s['empty_rate_mean'].mean():.4f} | q>thresh={s['q_gt_collapse_thresh_mean'].mean():.2f}"
        )

    logger.info("Round 02 core experiments complete in %.2fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
