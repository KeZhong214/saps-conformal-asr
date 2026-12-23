"""Round 05 Speech/ASR Large-Vocabulary (K=51,864) Conformal Prediction Runner.

Produces:
  - results/tables/speech_asr_model_stats.csv
  - results/tables/speech_asr_extension_summary.csv (72 rows: 4 settings x 2 alphas x 9 methods)
  - results/tables/speech_asr_wilcoxon.csv (paired two-sided Wilcoxon tests vs SAPS and APS)
  - results/tables/speech_asr_cross_snr_shift.csv (Clean-calibrated -> Clean / SNR 10dB / SNR 5dB)
  - results/raw_runs/round5_per_seed.csv
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conformal.large_vocab_solver import (
    compute_rank_probs_and_summary,
    compute_speech_model_stats,
    evaluate_metrics_from_rank_outputs,
    fit_and_predict_method_rank,
    reconstruct_sorted_logits_f64,
)
from src.conformal.predictor import make_disjoint_split, verify_splits_disjoint
from src.data.speech_asr_loader import (
    SPEECH_SETTINGS,
    extract_all_speech_logits,
    load_cached_speech_logits,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

METHODS = [
    "LAC",
    "APS",
    "RAPS",
    "SAPS",
    "MEA-SAPS(eta=0.5)",
    "RC-SAPS",
    "RC-MEA-SAPS",
    "ConfTS-SAPS",
    "ConfTS-RC-MEA-SAPS",
]

GRIDS: dict[str, Any] = {
    "raps_k_reg": [1, 2, 5, 10],
    "raps_lam": [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20],
    "lam": [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50],
    "kappa": [0.0, 0.25, 0.50, 0.75, 1.00],
    "beta": [0.0, 0.25, 0.50, 0.75],
    "gamma": [0.0, 0.25, 0.50, 0.75],
    "confts_temp": [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0],
}


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.allclose(diff, 0.0, atol=1e-15):
        return 0.0, 1.0
    res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    pval = float(res.pvalue)
    return float(res.statistic), (pval if np.isfinite(pval) else 1.0)


def aggregate_speech_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = [
        "coverage", "apss", "vocab_pruning_pct", "median_size", "p90_size",
        "empty_rate", "escv", "escv_weighted", "escv_including_empty", "sscv",
        "wccg_conf", "singleton_rate", "highconf_singleton_rate",
        "highconf_forced_ge2", "highconf90_singleton_rate",
        "best_temp", "best_kappa",
    ]
    out = df.groupby(group_cols, as_index=False, sort=False).agg({c: ["mean", "std"] for c in metric_cols})
    out.columns = [c[0] if c[1] == "" else f"{c[0]}_{c[1]}" for c in out.columns]
    cnts = df.groupby(group_cols, as_index=False, sort=False)["seed"].count().rename(columns={"seed": "n_seeds"})
    return out.merge(cnts, on=group_cols, how="left")


def main() -> None:
    t0 = time.perf_counter()
    tables_dir = PROJECT_ROOT / "results" / "tables"
    raw_dir = PROJECT_ROOT / "results" / "raw_runs"
    logits_dir = PROJECT_ROOT / "data" / "cached_logits"
    tables_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/4: Extracting/loading full K=51,864 Whisper logits on LibriSpeech dev-clean...")
    extract_all_speech_logits(PROJECT_ROOT, n_utterances=2500, batch_size=16, force_recompute=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running rank-space float64 conformal solver on %s", device)

    seeds = list(range(42, 52))
    alphas = [0.05, 0.10]
    n_pool, n_tune, n_cal, n_test = 2500, 500, 1000, 1000
    min_stratum_test = 15
    splits_by_seed = {s: make_disjoint_split(n_pool, s, n_tune, n_cal, n_test) for s in seeds}
    sp_chk = verify_splits_disjoint(splits_by_seed, expected_sizes={"tune": n_tune, "cal": n_cal, "test": n_test})
    if not sp_chk["all_splits_pairwise_disjoint"]:
        raise RuntimeError("Speech split disjointness verification FAILED!")

    # Load stats & run matched-condition evaluation
    model_stats_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    loaded_meta: dict[str, dict[str, Any]] = {}
    base_clean_cache: dict[str, Any] = {}

    for s_cfg in SPEECH_SETTINGS:
        s_key = s_cfg["key"]
        npz_p = logits_dir / f"speech_{s_key}.npz"
        pack = load_cached_speech_logits(npz_p)
        meta = pack["meta"]
        loaded_meta[s_key] = meta

        z_f64 = reconstruct_sorted_logits_f64(
            pack["sorted_logits_fp16"], pack["sorted_logits_top2048_fp32"], device=device
        )
        tr0_np = pack["true_rank0"]
        tr0_t = torch.as_tensor(tr0_np, device=device, dtype=torch.long)
        vocab_size = int(z_f64.shape[1])

        st = compute_speech_model_stats(z_f64, tr0_np, chunk_size=250)
        model_stats_rows.append({
            "setting_key": s_key,
            "display_name": s_cfg["display_name"],
            "model_id": s_cfg["model_id"],
            "snr_db": s_cfg["snr_db"] if s_cfg["snr_db"] is not None else "clean",
            **st,
        })
        logger.info(
            "[%s] Top1=%.2f%% Top5=%.2f%% ECE=%.4f NLL=%.4f Hnorm=%.4f p1>99=%.1f%% p1>90=%.1f%%",
            s_key, 100.0 * st["top1_acc"], 100.0 * st["top5_acc"], st["ece"], st["nll"],
            st["mean_norm_entropy"], st["pct_p1_gt_99"], st["pct_p1_gt_90"],
        )

        # Unmodified T=1.0 raw_p1 for strict Round 04 [B1] evaluation invariance
        _, _, raw_p1_all, _ = compute_rank_probs_and_summary(z_f64, temperature=1.0, chunk_size=250)

        t_s = time.perf_counter()
        for alpha in alphas:
            for seed in seeds:
                sp = splits_by_seed[seed]
                it, ic, ite = sp["tune"], sp["cal"], sp["test"]
                raw_p1_test = raw_p1_all[ite]
                ct_temp_cache: float | None = None

                for m_name in METHODS:
                    res = fit_and_predict_method_rank(
                        method=m_name,
                        sorted_logits=z_f64,
                        true_rank0=tr0_t,
                        tune_idx=it, cal_idx=ic, test_idx=ite,
                        alpha=alpha, seed=seed, grids=GRIDS,
                        pool_size=n_pool, n_inner_splits=5,
                        min_stratum_size=min_stratum_test, chunk_size=250,
                        confts_t_override=ct_temp_cache if m_name == "ConfTS-RC-MEA-SAPS" else None,
                    )
                    if m_name == "ConfTS-SAPS":
                        ct_temp_cache = res["best_temp"]

                    met = evaluate_metrics_from_rank_outputs(
                        sizes=res["sizes"], covered=res["covered"], raw_p1=raw_p1_test,
                        alpha=alpha, min_stratum_size=min_stratum_test, vocab_size=vocab_size,
                    )
                    matched_rows.append({
                        "setting_key": s_key,
                        "display_name": s_cfg["display_name"],
                        "alpha": alpha, "seed": seed, "method": m_name,
                        "q_hat": res["q_hat"],
                        "best_lam": res["best_lam"],
                        "best_k_reg": res["best_k_reg"],
                        "best_temp": res["best_temp"],
                        "best_kappa": res["best_kappa"],
                        "best_beta": res["best_beta"],
                        "best_gamma": res["best_gamma"],
                        **met,
                    })

        logger.info("Finished matched benchmark for %s in %.1fs", s_key, time.perf_counter() - t_s)
        if s_key == "whisper_base_clean":
            base_clean_cache = {"z_f64": z_f64, "tr0_t": tr0_t, "raw_p1_all": raw_p1_all, "vocab_size": vocab_size}
        else:
            del z_f64, tr0_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

    df_stats = pd.DataFrame(model_stats_rows)
    df_stats.to_csv(tables_dir / "speech_asr_model_stats.csv", index=False, encoding="utf-8")

    df_matched_raw = pd.DataFrame(matched_rows)
    df_matched_raw.to_csv(raw_dir / "round5_per_seed.csv", index=False, encoding="utf-8")

    df_summary = aggregate_speech_summary(df_matched_raw, ["setting_key", "display_name", "alpha", "method"])
    df_summary.to_csv(tables_dir / "speech_asr_extension_summary.csv", index=False, encoding="utf-8")

    # Step 3: Cross-SNR acoustic shift (Clean-calibrated -> Clean / SNR 10dB / SNR 5dB)
    logger.info("Step 3/4: Running Clean-calibrated -> Noisy-tested cross-SNR acoustic shift...")
    z_clean = base_clean_cache["z_f64"]
    tr_clean = base_clean_cache["tr0_t"]
    vocab_size = base_clean_cache["vocab_size"]
    raw_p1_clean = base_clean_cache["raw_p1_all"]

    shift_rows: list[dict[str, Any]] = []
    shift_targets = [
        ("whisper_base_clean", "Clean", z_clean, tr_clean, raw_p1_clean),
    ]
    for sk, snr_lbl in [("whisper_base_snr10", "SNR 10dB"), ("whisper_base_snr5", "SNR 5dB")]:
        pk = load_cached_speech_logits(logits_dir / f"speech_{sk}.npz")
        zs = reconstruct_sorted_logits_f64(pk["sorted_logits_fp16"], pk["sorted_logits_top2048_fp32"], device=device)
        trs = torch.as_tensor(pk["true_rank0"], device=device, dtype=torch.long)
        _, _, p1s, _ = compute_rank_probs_and_summary(zs, temperature=1.0, chunk_size=250)
        shift_targets.append((sk, snr_lbl, zs, trs, p1s))

    for target_key, snr_lbl, z_eval, tr_eval, raw_p1_eval in shift_targets:
        for alpha in alphas:
            for seed in seeds:
                sp = splits_by_seed[seed]
                it, ic, ite = sp["tune"], sp["cal"], sp["test"]
                ct_temp_cache = None
                for m_name in METHODS:
                    res = fit_and_predict_method_rank(
                        method=m_name,
                        sorted_logits=z_clean, true_rank0=tr_clean,
                        tune_idx=it, cal_idx=ic, test_idx=ite,
                        alpha=alpha, seed=seed, grids=GRIDS,
                        pool_size=n_pool, n_inner_splits=5,
                        min_stratum_size=min_stratum_test, chunk_size=250,
                        confts_t_override=ct_temp_cache if m_name == "ConfTS-RC-MEA-SAPS" else None,
                        eval_logits=z_eval, eval_true_rank0=tr_eval,
                    )
                    if m_name == "ConfTS-SAPS":
                        ct_temp_cache = res["best_temp"]
                    met = evaluate_metrics_from_rank_outputs(
                        sizes=res["sizes"], covered=res["covered"], raw_p1=raw_p1_eval[ite],
                        alpha=alpha, min_stratum_size=min_stratum_test, vocab_size=vocab_size,
                    )
                    shift_rows.append({
                        "cal_setting": "whisper_base_clean",
                        "test_setting": target_key,
                        "test_snr_label": snr_lbl,
                        "alpha": alpha, "seed": seed, "method": m_name,
                        "best_temp": res["best_temp"], "best_kappa": res["best_kappa"],
                        **met,
                    })

    df_shift = aggregate_speech_summary(
        pd.DataFrame(shift_rows), ["cal_setting", "test_setting", "test_snr_label", "alpha", "method"]
    )
    df_shift.to_csv(tables_dir / "speech_asr_cross_snr_shift.csv", index=False, encoding="utf-8")

    # Step 4: Paired two-sided Wilcoxon tests vs SAPS and APS
    logger.info("Step 4/4: Computing paired Wilcoxon tests vs SAPS & APS...")
    wil_rows: list[dict[str, Any]] = []
    for s_cfg in SPEECH_SETTINGS:
        sk = s_cfg["key"]
        sub_s = df_matched_raw[df_matched_raw["setting_key"] == sk]
        for alpha in alphas:
            sub_a = sub_s[np.isclose(sub_s["alpha"], alpha)]
            for base_m in ["SAPS", "APS"]:
                s_base = sub_a[sub_a["method"] == base_m].sort_values("seed")
                for cand_m in METHODS:
                    if cand_m == base_m:
                        continue
                    s_cand = sub_a[sub_a["method"] == cand_m].sort_values("seed")
                    for metric in ["apss", "escv", "sscv", "wccg_conf", "singleton_rate", "highconf_singleton_rate"]:
                        xc = s_cand[metric].to_numpy(dtype=np.float64)
                        xb = s_base[metric].to_numpy(dtype=np.float64)
                        if np.any(np.isnan(xc)) or np.any(np.isnan(xb)):
                            stat, pval = float("nan"), float("nan")
                        else:
                            stat, pval = safe_wilcoxon(xc, xb)
                        diff_m = float(np.nanmean(xc - xb))
                        wil_rows.append({
                            "setting_key": sk, "display_name": s_cfg["display_name"],
                            "alpha": alpha, "candidate": cand_m, "baseline": base_m,
                            "metric": metric, "cand_mean": float(np.nanmean(xc)),
                            "base_mean": float(np.nanmean(xb)), "diff_mean": diff_m,
                            "wilcoxon_stat": stat, "p_value": pval,
                            "significant_005": bool(np.isfinite(pval) and pval < 0.05),
                        })
    pd.DataFrame(wil_rows).to_csv(tables_dir / "speech_asr_wilcoxon.csv", index=False, encoding="utf-8")

    # Sanity print @ alpha=0.10
    print("\n=== Round 05 Speech/ASR Summary @ alpha=0.10 (10-seed mean) ===")
    s10 = df_summary[np.isclose(df_summary["alpha"], 0.10)]
    for s_cfg in SPEECH_SETTINGS:
        print(f"\n--- {s_cfg['display_name']} ---")
        sub = s10[s10["setting_key"] == s_cfg["key"]]
        for _, r in sub.iterrows():
            print(
                f"  {r['method']:20s} | Cov={r['coverage_mean']:.4f} | APSS={r['apss_mean']:8.2f} "
                f"(Prune={r['vocab_pruning_pct_mean']:.3f}%) | Med={r['median_size_mean']:.1f} | "
                f"ESCV={r['escv_mean']:.4f} | Sing={r['singleton_rate_mean']:.3f} | HC99={r['highconf_singleton_rate_mean']:.3f}"
            )
    logger.info("Round 05 Speech/ASR complete in %.1fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
