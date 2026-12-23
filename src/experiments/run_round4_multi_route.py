"""Round 04 Multi-Route Deep-Research Benchmark Runner.

Evaluates 6 new methods against the 5 verified Round 03 baselines (LAC, APS, RAPS,
SAPS, MEA-SAPS(eta=0.5)) on the exact same 10 strictly disjoint splits (1000/4000/5000)
for CIFAR-100 and CIFAR-10 (4 backbones each, alpha in {0.05, 0.10}):
  - RC-SAPS (Step A: bounded residual-confidence barrier, eta=0.5)
  - RC-MEA-SAPS (Step A: staged residual + margin + entropy gating, eta=0.5)
  - ConfTS-SAPS (Step B Route 1: order-preserving conformal temp scaling, APSS obj)
  - Entmax-SAPS (Step B Route 2: exact 1.5-Entmax sparse projection, APSS obj)
  - Clustered-SAPS (Step B Route 3: tune-only difficulty-clustered Mondrian SAPS)
  - ConfTS-RC-MEA-SAPS (Synergistic fusion: ConfTS t* + staged RC-MEA-SAPS)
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

from src.conformal.advanced_methods import (
    fit_predict_clustered_saps,
    fit_predict_entmax_saps,
    fit_predict_rc_mea_saps,
    tune_confts_saps_inner,
    tune_entmax_saps_inner,
    tune_rc_mea_saps_inner,
)
from src.conformal.predictor import fit_and_predict_split, make_disjoint_split
from src.conformal.scores import softmax_np, sort_probs_descending
from src.data.vision_loader import load_cached_logits
from src.evaluation.metrics import evaluate_prediction_sets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.allclose(diff, 0.0, atol=1e-15):
        return 0.0, 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    pval = float(res.pvalue)
    return float(res.statistic), (pval if np.isfinite(pval) else 1.0)


def compute_extra_metrics(
    ps: np.ndarray,
    probs_test: np.ndarray,
    labels_test: np.ndarray,
    alpha: float,
    min_stratum: int,
) -> dict[str, float]:
    met = evaluate_prediction_sets(ps, labels_test, probs_test, alpha, min_stratum)
    sizes = np.sum(ps, axis=1)
    p1 = np.max(probs_test, axis=1)
    hc_mask = p1 > 0.99
    if np.any(hc_mask):
        hc_sing = float(np.mean(sizes[hc_mask] == 1))
        hc_ge2 = float(np.mean(sizes[hc_mask] >= 2))
        hc_empty = float(np.mean(sizes[hc_mask] == 0))
        assert abs(hc_sing + hc_ge2 + hc_empty - 1.0) < 1e-12, (
            f"High-conf partition mismatch: {hc_sing} + {hc_ge2} + {hc_empty} != 1"
        )
    else:
        hc_sing = float("nan")
        hc_ge2 = float("nan")
    return {
        **met,
        "singleton_rate": float(np.mean(sizes == 1)),
        "highconf_singleton_rate": hc_sing if np.isfinite(hc_sing) else 0.0,
        "highconf_forced_ge2": hc_ge2 if np.isfinite(hc_ge2) else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    logits_dir = PROJECT_ROOT / "data" / "cached_logits"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    raw_dir = PROJECT_ROOT / "results" / "raw_runs"

    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    alphas: list[float] = [0.05, 0.10]
    n_tune = int(cfg["splits"]["n_tune"])
    n_cal = int(cfg["splits"]["n_cal"])
    n_test = int(cfg["splits"]["n_test"])
    pool_size = int(cfg["splits"]["vision_pool_size"])
    n_inner = int(cfg["splits"]["inner_tune_splits"])
    min_stratum = int(cfg["splits"]["escv_min_stratum_size"])
    splits_by_seed = {s: make_disjoint_split(pool_size, s, n_tune, n_cal, n_test) for s in seeds}

    hg = cfg["hyperparameter_grids"]
    lam_grid = [float(l) for l in hg["saps"]["lam"]]
    beta_grid = [float(b) for b in hg["mea_saps"]["beta"]]
    gamma_grid = [float(g) for g in hg["mea_saps"]["gamma"]]
    kappa_grid = [0.0, 0.30, 0.50, 0.75, 1.00]
    confts_temps = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    entmax_temps = [0.75, 1.0, 1.5, 2.0]

    # Reuse exact bit-identical Round 03 baseline runs for LAC, APS, RAPS, SAPS, MEA-SAPS(eta=0.5)
    keep_baselines = ["LAC", "APS", "RAPS", "SAPS", "MEA-SAPS(eta=0.5)"]
    r3_raw = pd.read_csv(raw_dir / "round2_per_seed.csv")
    r3_sub = r3_raw[r3_raw["method"].isin(keep_baselines)].copy()
    keep_cols = [
        "dataset", "model_key", "display_name", "alpha", "seed", "method",
        "best_lam", "best_temp", "best_kappa", "best_beta", "best_gamma",
        "coverage", "apss", "empty_rate", "escv", "escv_weighted", "escv_including_empty",
        "sscv", "wccg_class", "wccg_conf", "singleton_rate",
        "highconf_singleton_rate", "highconf_forced_ge2",
    ]
    r3_sub["best_temp"] = 1.0
    r3_sub["best_kappa"] = 0.0
    rows: list[dict[str, Any]] = r3_sub[keep_cols].to_dict(orient="records")

    new_methods = [
        "RC-SAPS",
        "RC-MEA-SAPS",
        "ConfTS-SAPS",
        "Entmax-SAPS",
        "Clustered-SAPS",
        "ConfTS-RC-MEA-SAPS",
    ]

    for ds_name, ds_cfg in cfg["vision_benchmarks"].items():
        ds_key = ds_name.lower()
        n_clusters = 4 if ds_key == "cifar100" else 2
        for model_cfg in ds_cfg["models"]:
            m_key = model_cfg["key"]
            disp = model_cfg["display_name"]
            logits, labels, _ = load_cached_logits(logits_dir / f"{ds_key}_{m_key}.npz")
            probs = softmax_np(logits)
            t_m = time.perf_counter()

            for alpha in alphas:
                for seed in seeds:
                    sp = splits_by_seed[seed]
                    it, ic, ite = sp["tune"], sp["cal"], sp["test"]
                    lt, lc, lte = logits[it], logits[ic], logits[ite]
                    pt, pc, pte = probs[it], probs[ic], probs[ite]
                    yt, yc, yte = labels[it], labels[ic], labels[ite]

                    base_info = {
                        "dataset": ds_key, "model_key": m_key, "display_name": disp,
                        "alpha": alpha, "seed": seed,
                    }

                    # 1. RC-SAPS (beta=0, gamma=0, eta=0.5)
                    bp_rc, r_ref, hs = tune_rc_mea_saps_inner(
                        pt, yt, it, alpha, seed,
                        lam_grid=lam_grid, kappa_grid=kappa_grid,
                        beta_grid=[0.0], gamma_grid=[0.0], eta=0.5,
                        n_inner_splits=n_inner, pool_size=pool_size, min_stratum_size=min_stratum,
                    )
                    _, ps_rc = fit_predict_rc_mea_saps(
                        pc, yc, ic, pte, ite, alpha, seed, bp_rc, r_ref, hs, pool_size
                    )
                    rows.append({
                        **base_info, "method": "RC-SAPS",
                        "best_lam": bp_rc["lam"], "best_temp": 1.0, "best_kappa": bp_rc["kappa"],
                        "best_beta": 0.0, "best_gamma": 0.0,
                        **compute_extra_metrics(ps_rc, pte, yte, alpha, min_stratum),
                    })

                    # 2. RC-MEA-SAPS (staged, eta=0.5)
                    bp_rm, r_ref_m, hs_m = tune_rc_mea_saps_inner(
                        pt, yt, it, alpha, seed,
                        lam_grid=lam_grid, kappa_grid=kappa_grid,
                        beta_grid=beta_grid, gamma_grid=gamma_grid, eta=0.5,
                        n_inner_splits=n_inner, pool_size=pool_size, min_stratum_size=min_stratum,
                        staged=True,
                    )
                    _, ps_rm = fit_predict_rc_mea_saps(
                        pc, yc, ic, pte, ite, alpha, seed, bp_rm, r_ref_m, hs_m, pool_size
                    )
                    rows.append({
                        **base_info, "method": "RC-MEA-SAPS",
                        "best_lam": bp_rm["lam"], "best_temp": 1.0, "best_kappa": bp_rm["kappa"],
                        "best_beta": bp_rm["beta"], "best_gamma": bp_rm["gamma"],
                        **compute_extra_metrics(ps_rm, pte, yte, alpha, min_stratum),
                    })

                    # 3. ConfTS-SAPS (order-preserving temp scaling, APSS obj)
                    bp_ct = tune_confts_saps_inner(
                        lt, yt, it, alpha, seed,
                        temp_grid=confts_temps, lam_grid=lam_grid,
                        n_inner_splits=n_inner, pool_size=pool_size,
                    )
                    t_star = float(bp_ct["temperature"])
                    pt_ts = softmax_np(lt / t_star)
                    pc_ts = softmax_np(lc / t_star)
                    pte_ts = softmax_np(lte / t_star)
                    _, ps_ct = fit_and_predict_split(
                        pc_ts, yc, ic, pte_ts, ite, "SAPS", alpha, seed,
                        params={"lam": bp_ct["lam"]}, pool_size=pool_size,
                    )
                    rows.append({
                        **base_info, "method": "ConfTS-SAPS",
                        "best_lam": bp_ct["lam"], "best_temp": t_star, "best_kappa": 0.0,
                        "best_beta": 0.0, "best_gamma": 0.0,
                        **compute_extra_metrics(ps_ct, pte, yte, alpha, min_stratum),
                    })

                    # 4. Entmax-SAPS (exact 1.5-Entmax sparse simplex projection, APSS obj)
                    bp_em = tune_entmax_saps_inner(
                        lt, yt, it, alpha, seed,
                        temp_grid=entmax_temps, lam_grid=lam_grid,
                        n_inner_splits=n_inner, pool_size=pool_size,
                    )
                    _, ps_em = fit_predict_entmax_saps(
                        lc, yc, ic, lte, ite, alpha, seed, bp_em, pool_size=pool_size
                    )
                    rows.append({
                        **base_info, "method": "Entmax-SAPS",
                        "best_lam": bp_em["lam"], "best_temp": bp_em["temperature"], "best_kappa": 0.0,
                        "best_beta": 0.0, "best_gamma": 0.0,
                        **compute_extra_metrics(ps_em, pte, yte, alpha, min_stratum),
                    })

                    # 5. Clustered-SAPS (tune-only q75 class clustering, exact Mondrian calibration)
                    _, ps_cl, _, lam_cl = fit_predict_clustered_saps(
                        pt, yt, it, pc, yc, ic, pte, ite,
                        alpha=alpha, seed=seed, lam_grid=lam_grid,
                        n_clusters=n_clusters, min_class_count=5,
                        n_inner_splits=n_inner, pool_size=pool_size,
                    )
                    rows.append({
                        **base_info, "method": "Clustered-SAPS",
                        "best_lam": lam_cl, "best_temp": 1.0, "best_kappa": 0.0,
                        "best_beta": 0.0, "best_gamma": 0.0,
                        **compute_extra_metrics(ps_cl, pte, yte, alpha, min_stratum),
                    })

                    # 6. Synergistic Fusion: ConfTS-RC-MEA-SAPS (reuse exact t_star from D_tune!)
                    bp_f, r_ref_f, hs_f = tune_rc_mea_saps_inner(
                        pt_ts, yt, it, alpha, seed,
                        lam_grid=lam_grid, kappa_grid=kappa_grid,
                        beta_grid=beta_grid, gamma_grid=gamma_grid, eta=0.5,
                        n_inner_splits=n_inner, pool_size=pool_size, min_stratum_size=min_stratum,
                        staged=True,
                    )
                    _, ps_f = fit_predict_rc_mea_saps(
                        pc_ts, yc, ic, pte_ts, ite, alpha, seed, bp_f, r_ref_f, hs_f, pool_size
                    )
                    rows.append({
                        **base_info, "method": "ConfTS-RC-MEA-SAPS",
                        "best_lam": bp_f["lam"], "best_temp": t_star, "best_kappa": bp_f["kappa"],
                        "best_beta": bp_f["beta"], "best_gamma": bp_f["gamma"],
                        **compute_extra_metrics(ps_f, pte, yte, alpha, min_stratum),
                    })

            logger.info("Finished %s / %s in %.2fs", ds_key, disp, time.perf_counter() - t_m)

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(raw_dir / "round4_per_seed.csv", index=False, encoding="utf-8")

    all_methods = keep_baselines + new_methods
    gcols = ["dataset", "model_key", "display_name", "alpha", "method"]
    mcols = [
        "coverage", "apss", "empty_rate", "escv", "escv_weighted", "escv_including_empty",
        "sscv", "wccg_class", "wccg_conf", "singleton_rate",
        "highconf_singleton_rate", "highconf_forced_ge2", "best_temp", "best_kappa",
    ]
    summary = df_raw.groupby(gcols, as_index=False, sort=False).agg({c: ["mean", "std"] for c in mcols})
    summary.columns = [c[0] if c[1] == "" else f"{c[0]}_{c[1]}" for c in summary.columns]
    cnts = df_raw.groupby(gcols, as_index=False, sort=False)["seed"].count().rename(columns={"seed": "n_seeds"})
    summary = summary.merge(cnts, on=gcols, how="left")
    summary.to_csv(tables_dir / "round4_multi_route_comparison.csv", index=False, encoding="utf-8")

    # Paired Wilcoxon tests vs SAPS (10 seeds)
    wil_rows: list[dict[str, Any]] = []
    for ds_key in ["cifar100", "cifar10"]:
        sub_ds = df_raw[df_raw["dataset"] == ds_key]
        for m_key in sub_ds["model_key"].unique():
            sub_m = sub_ds[sub_ds["model_key"] == m_key]
            disp = str(sub_m["display_name"].iloc[0])
            for alpha in alphas:
                sub_a = sub_m[np.isclose(sub_m["alpha"], alpha)]
                s_base = sub_a[sub_a["method"] == "SAPS"].sort_values("seed")
                for cand in ["MEA-SAPS(eta=0.5)"] + new_methods:
                    s_cand = sub_a[sub_a["method"] == cand].sort_values("seed")
                    for metric in ["apss", "escv", "sscv", "wccg_class", "wccg_conf", "highconf_singleton_rate"]:
                        xc = s_cand[metric].to_numpy(dtype=np.float64)
                        xb = s_base[metric].to_numpy(dtype=np.float64)
                        stat, pval = safe_wilcoxon(xc, xb)
                        diff_m = float(np.mean(xc - xb))
                        wil_rows.append({
                            "dataset": ds_key, "model_key": m_key, "display_name": disp,
                            "alpha": alpha, "candidate": cand, "baseline": "SAPS",
                            "metric": metric, "cand_mean": float(np.mean(xc)),
                            "base_mean": float(np.mean(xb)), "diff_mean": diff_m,
                            "wilcoxon_stat": stat, "p_value": pval,
                            "significant_005": bool(pval < 0.05),
                        })
    pd.DataFrame(wil_rows).to_csv(tables_dir / "round4_wilcoxon_vs_saps.csv", index=False, encoding="utf-8")

    # Headline summary
    print("\n=== Round 04 CIFAR-100 @ alpha=0.10 (4-model mean, 10 seeds) ===")
    c100_10 = summary[(summary["dataset"] == "cifar100") & (np.isclose(summary["alpha"], 0.10))]
    for meth in all_methods:
        s = c100_10[c100_10["method"] == meth]
        print(
            f"{meth:20s} | Cov={s['coverage_mean'].mean():.4f} | APSS={s['apss_mean'].mean():.3f} | "
            f"ESCV={s['escv_mean'].mean():.4f} | SSCV={s['sscv_mean'].mean():.4f} | "
            f"WCCG_c={s['wccg_class_mean'].mean():.4f} | WCCG_p={s['wccg_conf_mean'].mean():.4f} | "
            f"HC_sing={s['highconf_singleton_rate_mean'].mean():.3f} | Empty={s['empty_rate_mean'].mean():.4f}"
        )

    print("\n=== Round 04 CIFAR-100 @ alpha=0.05 (4-model mean, 10 seeds) ===")
    c100_05 = summary[(summary["dataset"] == "cifar100") & (np.isclose(summary["alpha"], 0.05))]
    for meth in all_methods:
        s = c100_05[c100_05["method"] == meth]
        print(
            f"{meth:20s} | Cov={s['coverage_mean'].mean():.4f} | APSS={s['apss_mean'].mean():.3f} | "
            f"ESCV={s['escv_mean'].mean():.4f} | WCCG_c={s['wccg_class_mean'].mean():.4f} | "
            f"HC_sing={s['highconf_singleton_rate_mean'].mean():.3f} | Empty={s['empty_rate_mean'].mean():.4f}"
        )

    logger.info("Round 04 multi-route benchmark complete in %.2fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
