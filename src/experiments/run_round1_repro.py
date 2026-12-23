"""End-to-end Round 1 reproduction runner for ICML 2024 SAPS and calibration diagnostics."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conformal.predictor import (
    fit_and_predict_split,
    make_disjoint_split,
    tune_hyperparams_inner,
    verify_splits_disjoint,
)
from src.conformal.scores import softmax_np
from src.data.vision_loader import ensure_cached_logits, load_cached_logits
from src.evaluation.metrics import evaluate_prediction_sets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def build_param_grids(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Construct hyperparameter grids from experiment_config.yaml."""
    hg = cfg["hyperparameter_grids"]
    raps_grid = [
        {"k_reg": int(k_reg), "lam": float(lam)}
        for k_reg in hg["raps"]["k_reg"]
        for lam in hg["raps"]["lam"]
    ]
    saps_grid = [{"lam": float(lam)} for lam in hg["saps"]["lam"]]
    return {"LAC": [], "APS": [], "RAPS": raps_grid, "SAPS": saps_grid}


def aggregate_results(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into mean/std summary table."""
    group_cols = ["dataset", "model_key", "display_name", "alpha", "method"]
    metric_cols = [
        "coverage",
        "apss",
        "empty_rate",
        "escv",
        "escv_weighted",
        "escv_num_strata",
        "escv_including_empty",
        "sscv",
        "wccg_class",
        "wccg_conf",
        "q_hat",
    ]
    agg_dict: dict[str, list[str]] = {}
    for mc in metric_cols:
        agg_dict[mc] = ["mean", "std"]
    summary = df_raw.groupby(group_cols, as_index=False, sort=False).agg(agg_dict)
    # Flatten MultiIndex columns
    flat_cols = []
    for col in summary.columns:
        if isinstance(col, tuple):
            if col[1] == "":
                flat_cols.append(col[0])
            else:
                flat_cols.append(f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(str(col))
    summary.columns = flat_cols
    counts = df_raw.groupby(group_cols, as_index=False, sort=False)["seed"].count()
    counts = counts.rename(columns={"seed": "n_seeds"})
    summary = summary.merge(counts, on=group_cols, how="left")
    # Ensure exact ddof=1 std is finite (replace NaN only if n_seeds==1, which never happens here)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    cfg_path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = PROJECT_ROOT / "results"
    tables_dir = results_dir / "tables"
    raw_dir = results_dir / "raw_runs"
    logits_dir = PROJECT_ROOT / "data" / "cached_logits"
    tables_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/3: Ensuring pretrained CIFAR logits are extracted and cached...")
    backbone_stats = ensure_cached_logits(cfg, PROJECT_ROOT, force_recompute=False)
    df_stats = pd.DataFrame(backbone_stats)
    stats_path = tables_dir / "backbone_calibration_stats.csv"
    df_stats.to_csv(stats_path, index=False, encoding="utf-8")
    logger.info("Saved %s (%d rows)", stats_path.name, len(df_stats))

    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    alphas: list[float] = [float(a) for a in cfg["alphas"]]
    n_tune = int(cfg["splits"]["n_tune"])
    n_cal = int(cfg["splits"]["n_cal"])
    n_test = int(cfg["splits"]["n_test"])
    pool_size = int(cfg["splits"]["vision_pool_size"])
    n_inner_splits = int(cfg["splits"]["inner_tune_splits"])
    min_stratum = int(cfg["splits"]["escv_min_stratum_size"])

    logger.info("Step 2/3: Generating and verifying strictly disjoint 3-way splits...")
    splits_by_seed = {
        s: make_disjoint_split(pool_size, s, n_tune=n_tune, n_cal=n_cal, n_test=n_test)
        for s in seeds
    }
    split_report = verify_splits_disjoint(
        splits_by_seed, expected_sizes={"tune": n_tune, "cal": n_cal, "test": n_test}
    )
    split_report_path = raw_dir / "split_integrity_check.json"
    split_report_path.write_text(
        json.dumps(split_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not split_report["all_splits_pairwise_disjoint"]:
        raise RuntimeError("Split disjointness verification FAILED!")
    logger.info("Verified all %d splits strictly pairwise disjoint.", len(seeds))

    param_grids = build_param_grids(cfg)
    methods = ["LAC", "APS", "RAPS", "SAPS"]
    records: list[dict[str, Any]] = []

    logger.info("Step 3/3: Running Round 1 conformal benchmark across datasets, models, alphas, seeds...")
    for ds_name, ds_cfg in cfg["vision_benchmarks"].items():
        ds_key = ds_name.lower()
        for model_cfg in ds_cfg["models"]:
            m_key = model_cfg["key"]
            disp = model_cfg["display_name"]
            logits, labels, _ = load_cached_logits(logits_dir / f"{ds_key}_{m_key}.npz")
            if logits.shape[0] != pool_size:
                raise ValueError(
                    f"Expected {pool_size} samples for {ds_key}/{m_key}, got {logits.shape[0]}"
                )
            probs = softmax_np(logits)
            t_m = time.perf_counter()

            for alpha in alphas:
                for seed in seeds:
                    sp = splits_by_seed[seed]
                    idx_tune, idx_cal, idx_test = sp["tune"], sp["cal"], sp["test"]
                    for method in methods:
                        best_params, _ = tune_hyperparams_inner(
                            probs_tune=probs[idx_tune],
                            labels_tune=labels[idx_tune],
                            tune_indices=idx_tune,
                            method=method,
                            alpha=alpha,
                            seed=seed,
                            param_grid=param_grids[method],
                            n_inner_splits=n_inner_splits,
                            pool_size=pool_size,
                        )
                        q_hat, pred_sets = fit_and_predict_split(
                            probs_cal=probs[idx_cal],
                            labels_cal=labels[idx_cal],
                            cal_indices=idx_cal,
                            probs_test=probs[idx_test],
                            test_indices=idx_test,
                            method=method,
                            alpha=alpha,
                            seed=seed,
                            params=best_params,
                            pool_size=pool_size,
                        )
                        metrics = evaluate_prediction_sets(
                            pred_sets=pred_sets,
                            labels=labels[idx_test],
                            probs=probs[idx_test],
                            alpha=alpha,
                            min_stratum_size=min_stratum,
                        )
                        records.append(
                            {
                                "dataset": ds_key,
                                "model_key": m_key,
                                "display_name": disp,
                                "alpha": alpha,
                                "seed": seed,
                                "method": method,
                                "best_lam": float(best_params["lam"]) if "lam" in best_params else np.nan,
                                "best_k_reg": int(best_params["k_reg"]) if "k_reg" in best_params else -1,
                                "q_hat": float(q_hat),
                                **metrics,
                            }
                        )
            logger.info("Finished %s / %s in %.2fs", ds_key, disp, time.perf_counter() - t_m)

    df_raw = pd.DataFrame(records)
    raw_csv_path = raw_dir / "round1_per_seed.csv"
    df_raw.to_csv(raw_csv_path, index=False, encoding="utf-8")

    df_sweep = aggregate_results(df_raw)
    sweep_path = tables_dir / "repro_cifar_alpha_sweep.csv"
    df_sweep.to_csv(sweep_path, index=False, encoding="utf-8")

    df_main = df_sweep[df_sweep["alpha"].isin([0.05, 0.10])].copy()
    main_path = tables_dir / "repro_cifar_main_summary.csv"
    df_main.to_csv(main_path, index=False, encoding="utf-8")

    # Quick log of headline CIFAR-100 @ alpha=0.10 comparison
    c100_10 = df_main[(df_main["dataset"] == "cifar100") & (np.isclose(df_main["alpha"], 0.10))]
    print("\n=== CIFAR-100 @ alpha=0.10 (10-seed mean ± std) ===")
    for _, row in c100_10.iterrows():
        print(
            f"{row['display_name']:12s} | {row['method']:4s} | "
            f"Cov={row['coverage_mean']:.4f}±{row['coverage_std']:.4f} | "
            f"APSS={row['apss_mean']:.3f}±{row['apss_std']:.3f} | "
            f"ESCV={row['escv_mean']:.4f}±{row['escv_std']:.4f} | "
            f"SSCV={row['sscv_mean']:.4f} | "
            f"Empty={row['empty_rate_mean']:.4f}"
        )
    logger.info(
        "Saved %s (%d rows), %s (%d rows), %s (%d rows). Total elapsed: %.2fs",
        raw_csv_path.name,
        len(df_raw),
        main_path.name,
        len(df_main),
        sweep_path.name,
        len(df_sweep),
        time.perf_counter() - t0,
    )


if __name__ == "__main__":
    main()
