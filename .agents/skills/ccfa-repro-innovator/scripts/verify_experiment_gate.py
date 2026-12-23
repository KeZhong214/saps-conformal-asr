#!/usr/bin/env python3
"""Automated verification gate for CCFA Repro-Innovator experiments."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def check_no_nan_inf(df: pd.DataFrame, name: str, errors: list[str]) -> None:
    num_df = df.select_dtypes(include=[np.number]).drop(columns=["snr_db"], errors="ignore")
    if num_df.isna().any().any():
        bad_cols = num_df.columns[num_df.isna().any()].tolist()
        errors.append(f"[NaN] {name} contains NaN in columns: {bad_cols}")
    arr = num_df.to_numpy(dtype=float, copy=False)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        errors.append(f"[Inf] {name} contains non-finite values")


def check_coverage_bounds(
    df: pd.DataFrame,
    name: str,
    n_test: int,
    n_seeds: int,
    errors: list[str],
    warnings: list[str],
) -> None:
    if not {"alpha", "coverage_mean"}.issubset(df.columns):
        return
    # Skip shifted corruption rows where exchangeability intentionally does not hold
    if "corruption" in df.columns:
        df = df[df["corruption"].isin(["clean", "none", ""]) | df["corruption"].isna()]
    for _, row in df.iterrows():
        alpha = float(row["alpha"])
        cov = float(row["coverage_mean"])
        target = 1.0 - alpha
        # Conservative 99.5% finite-sample tolerance accounting for calibration + test variance
        se = math.sqrt(target * (1.0 - target) / max(n_test, 1))
        tol = max(0.015, 4.0 * se / math.sqrt(max(n_seeds, 1)) + 0.008)
        if cov < target - tol:
            errors.append(
                f"[Coverage Violation] {name} row ({row.to_dict()}): "
                f"coverage_mean={cov:.4f} < target-tol ({target - tol:.4f})"
            )
        elif cov < target - 0.008:
            warnings.append(
                f"[Coverage Tight] {name}: coverage_mean={cov:.4f} vs target={target:.4f}"
            )


def verify_feedback_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    if not path.exists():
        errors.append(f"[Missing] Required feedback file not found: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"[JSON Error] Failed to parse {path}: {exc}")
        return None
    for key in ["round", "task_book", "executor_model", "status", "artifacts_produced", "key_metrics"]:
        if key not in data:
            errors.append(f"[Schema] {path.name} missing required key: {key}")
    if data.get("status") not in ("completed", "passed"):
        errors.append(f"[Status] {path.name} status is {data.get('status')!r}, expected 'completed'/'passed'")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SAPS reproduction & MEA-SAPS improvement gates.")
    parser.add_argument("--project-root", required=True, help="Path to 机器学习期末报告 root")
    parser.add_argument("--stage", choices=["round1", "round2", "all"], default="all")
    args = parser.parse_args()

    root = Path(args.project_root)
    tables_dir = root / "results" / "tables"
    figures_dir = root / "results" / "figures"
    raw_dir = root / "results" / "raw_runs"
    tb_dir = root / "task_books"

    errors: list[str] = []
    warnings: list[str] = []

    if args.stage in ("round1", "all"):
        fb1 = verify_feedback_json(tb_dir / "feedback_round_01.json", errors)
        r1_tables = [
            "repro_cifar_main_summary.csv",
            "repro_cifar_alpha_sweep.csv",
            "backbone_calibration_stats.csv",
        ]
        for tname in r1_tables:
            tp = tables_dir / tname
            if not tp.exists():
                errors.append(f"[Missing Table] {tp}")
                continue
            df = pd.read_csv(tp)
            if df.empty:
                errors.append(f"[Empty Table] {tp}")
            check_no_nan_inf(df, tname, errors)
            check_coverage_bounds(df, tname, n_test=5000, n_seeds=10, errors=errors, warnings=warnings)
        # Verify SAPS outperforms APS on CIFAR-100 APSS
        main_p = tables_dir / "repro_cifar_main_summary.csv"
        if main_p.exists():
            mdf = pd.read_csv(main_p)
            c100 = mdf[(mdf["dataset"] == "cifar100") & (np.isclose(mdf["alpha"], 0.10))]
            if not c100.empty:
                aps_sz = c100[c100["method"] == "APS"]["apss_mean"].mean()
                saps_sz = c100[c100["method"] == "SAPS"]["apss_mean"].mean()
                if not (np.isfinite(aps_sz) and np.isfinite(saps_sz) and saps_sz < aps_sz):
                    errors.append(
                        f"[Reproduction Trend] Expected SAPS APSS ({saps_sz:.3f}) < APS APSS ({aps_sz:.3f}) on CIFAR-100"
                    )
        if fb1 and fb1.get("unit_test_summary", {}).get("failed", 0) != 0:
            errors.append(f"[Unit Tests] feedback_round_01 reports failed unit tests: {fb1['unit_test_summary']}")

    if args.stage in ("round2", "all"):
        fb2 = verify_feedback_json(tb_dir / "feedback_round_02.json", errors)
        fb4 = verify_feedback_json(tb_dir / "feedback_round_04.json", errors)
        fb5 = verify_feedback_json(tb_dir / "feedback_round_05.json", errors)
        r2_tables = [
            "mea_saps_main_comparison.csv",
            "mea_saps_ablation.csv",
            "mea_saps_wilcoxon_tests.csv",
            "stress_temperature_sweep.csv",
            "stress_corruption_shift.csv",
            "round4_multi_route_comparison.csv",
            "round4_wilcoxon_vs_saps.csv",
            "speech_asr_model_stats.csv",
            "speech_asr_extension_summary.csv",
            "speech_asr_wilcoxon.csv",
            "speech_asr_cross_snr_shift.csv",
        ]
        for tname in r2_tables:
            tp = tables_dir / tname
            if not tp.exists():
                errors.append(f"[Missing Table] {tp}")
                continue
            df = pd.read_csv(tp)
            if df.empty:
                errors.append(f"[Empty Table] {tp}")
            check_no_nan_inf(df, tname, errors)
            if tname not in ("stress_corruption_shift.csv", "speech_asr_cross_snr_shift.csv"):
                nt = 1000 if "speech_asr" in tname else 5000
                check_coverage_bounds(df, tname, n_test=nt, n_seeds=10, errors=errors, warnings=warnings)
        # Check degeneracy invariant logged in raw_runs
        deg_p = raw_dir / "degeneracy_check.json"
        if not deg_p.exists():
            errors.append(f"[Missing Check] Degeneracy check artifact missing: {deg_p}")
        else:
            deg = json.loads(deg_p.read_text(encoding="utf-8"))
            max_diff = float(deg.get("max_abs_score_diff", 1.0))
            if max_diff > 1e-7:
                errors.append(f"[Degeneracy Fail] MEA-SAPS(0,0) vs SAPS max_abs_score_diff={max_diff} > 1e-7")
        # Check split disjointness invariant
        split_p = raw_dir / "split_integrity_check.json"
        if not split_p.exists():
            errors.append(f"[Missing Check] Split integrity artifact missing: {split_p}")
        else:
            sp = json.loads(split_p.read_text(encoding="utf-8"))
            if not sp.get("all_splits_pairwise_disjoint", False):
                errors.append(f"[Split Leakage] Split integrity check failed: {sp}")
        # Check figures exist (both png and pdf)
        pngs = list(figures_dir.glob("*.png")) if figures_dir.exists() else []
        pdfs = list(figures_dir.glob("*.pdf")) if figures_dir.exists() else []
        if len(pngs) < 7 or len(pdfs) < 7:
            errors.append(
                f"[Figures] Expected >= 7 publication figures in PNG and PDF, found {len(pngs)} PNG and {len(pdfs)} PDF"
            )
        for fb_label, fb in (("feedback_round_02", fb2), ("feedback_round_04", fb4), ("feedback_round_05", fb5)):
            if fb and fb.get("unit_test_summary", {}).get("failed", 0) != 0:
                errors.append(f"[Unit Tests] {fb_label} reports failed unit tests: {fb['unit_test_summary']}")

    report = {
        "stage": args.stage,
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        return 1
    print("ALL EXPERIMENT GATES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
