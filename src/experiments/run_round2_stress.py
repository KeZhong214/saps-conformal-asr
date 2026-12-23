"""Round 02 Expansion A: Temperature Miscalibration Spectrum & Real GPU Corruption Shift."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conformal.predictor import (
    fit_and_predict_split,
    make_disjoint_split,
    tune_hyperparams_inner,
    tune_mea_saps_inner,
)
from src.conformal.scores import softmax_np
from src.data.vision_loader import CIFAR_NORMALIZATION, load_cached_logits
from src.evaluation.metrics import (
    evaluate_prediction_sets,
    expected_calibration_error,
    negative_log_likelihood,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def fit_temperature_on_tune(logits_tune: np.ndarray, labels_tune: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL strictly on D_tune."""
    def nll_obj(t: float) -> float:
        p = softmax_np(logits_tune / float(t))
        return negative_log_likelihood(p, labels_tune)

    res = minimize_scalar(nll_obj, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_corruption(images: torch.Tensor, corruption: str, severity: int) -> torch.Tensor:
    """Apply image corruptions strictly in [0, 1] pixel space (deterministic)."""
    if corruption == "clean" or severity == 0:
        return images.clone()
    if corruption == "gaussian_noise":
        sigmas = {1: 0.04, 2: 0.08, 3: 0.14}
        gen = torch.Generator(device="cpu").manual_seed(2024 + severity)
        noise = torch.randn(images.shape, generator=gen, dtype=images.dtype) * sigmas[severity]
        return torch.clamp(images + noise, 0.0, 1.0)
    if corruption == "gaussian_blur":
        params = {1: (3, [0.6, 0.6]), 2: (5, [1.1, 1.1]), 3: (5, [1.8, 1.8])}
        ks, sig = params[severity]
        return torch.clamp(TF.gaussian_blur(images, kernel_size=[ks, ks], sigma=sig), 0.0, 1.0)
    if corruption == "contrast_shift":
        factors = {1: 0.7, 2: 0.5, 3: 0.3}
        c = factors[severity]
        return torch.clamp((images - 0.5) * c + 0.5, 0.0, 1.0)
    raise ValueError(f"Unknown corruption: {corruption}")


@torch.no_grad()
def extract_corrupted_logits(
    cfg: dict[str, Any],
    models: list[tuple[str, str, str]],
    corruptions: list[dict[str, Any]],
) -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
    """Run real GPU forward inference on corrupted CIFAR-100 test images and cache logits."""
    cache_dir = PROJECT_ROOT / "data" / "cached_logits" / "corrupted"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_dir = PROJECT_ROOT / "data" / "torch_hub_cache"
    data_dir = PROJECT_ROOT / "data" / "torchvision_cache"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean, std = CIFAR_NORMALIZATION["cifar100"]
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    results: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    # Load clean cached logits first
    for m_key, _, _ in models:
        lg, lb, _ = load_cached_logits(PROJECT_ROOT / "data" / "cached_logits" / f"cifar100_{m_key}.npz")
        results[(m_key, "clean", 0)] = (lg, lb)

    # Check if any corrupted cache is missing
    missing = [
        (m_key, hub_name, c_cfg["name"], sev)
        for m_key, hub_name, _ in models
        for c_cfg in corruptions
        for sev in c_cfg["severities"]
        if not (cache_dir / f"cifar100_{m_key}_{c_cfg['name']}_s{sev}.npz").exists()
    ]

    if missing:
        raw_ds = torchvision.datasets.CIFAR100(
            root=str(data_dir), train=False, transform=T.ToTensor(), download=False
        )
        all_imgs = torch.stack([raw_ds[i][0] for i in range(len(raw_ds))], dim=0)
        all_labels = np.array([raw_ds[i][1] for i in range(len(raw_ds))], dtype=np.int64)

        corrupted_normed: dict[tuple[str, int], torch.Tensor] = {}
        for c_cfg in corruptions:
            cn = c_cfg["name"]
            for sev in c_cfg["severities"]:
                c_imgs = apply_corruption(all_imgs, cn, int(sev))
                corrupted_normed[(cn, int(sev))] = (c_imgs - mean_t) / std_t

        torch.hub.set_dir(str(hub_dir))
        for m_key, hub_name, disp in models:
            model = torch.hub.load(
                "chenyaofo/pytorch-cifar-models", hub_name,
                pretrained=True, trust_repo=True, skip_validation=True,
            ).to(device).eval()
            for c_cfg in corruptions:
                cn = c_cfg["name"]
                for sev in c_cfg["severities"]:
                    npz_p = cache_dir / f"cifar100_{m_key}_{cn}_s{sev}.npz"
                    if npz_p.exists():
                        continue
                    tensor_x = corrupted_normed[(cn, int(sev))]
                    loader = DataLoader(TensorDataset(tensor_x), batch_size=256, shuffle=False)
                    chunks = []
                    for (bx,) in loader:
                        chunks.append(model(bx.to(device, non_blocking=True)).float().cpu().numpy())
                    logits_c = np.concatenate(chunks, axis=0)
                    np.savez_compressed(npz_p, logits=logits_c, labels=all_labels)
                    acc = float(np.mean(np.argmax(logits_c, axis=1) == all_labels))
                    logger.info("Extracted %s | %s s%d | Top1=%.2f%%", disp, cn, sev, 100.0 * acc)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for m_key, _, _ in models:
        for c_cfg in corruptions:
            cn = c_cfg["name"]
            for sev in c_cfg["severities"]:
                npz_p = cache_dir / f"cifar100_{m_key}_{cn}_s{sev}.npz"
                with np.load(npz_p, allow_pickle=False) as d:
                    results[(m_key, cn, int(sev))] = (d["logits"].astype(np.float64), d["labels"].astype(np.int64))
    return results


def agg_table(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    agg_dict = {mc: ["mean", "std"] for mc in metric_cols}
    out = df.groupby(group_cols, as_index=False, sort=False).agg(agg_dict)
    out.columns = [c[0] if c[1] == "" else f"{c[0]}_{c[1]}" for c in out.columns]
    cnts = df.groupby(group_cols, as_index=False, sort=False)["seed"].count().rename(columns={"seed": "n_seeds"})
    return out.merge(cnts, on=group_cols, how="left")


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    alpha = 0.10
    n_tune = int(cfg["splits"]["n_tune"])
    n_cal = int(cfg["splits"]["n_cal"])
    n_test = int(cfg["splits"]["n_test"])
    pool_size = int(cfg["splits"]["vision_pool_size"])
    n_inner_splits = int(cfg["splits"]["inner_tune_splits"])
    min_stratum = int(cfg["splits"]["escv_min_stratum_size"])
    splits_by_seed = {s: make_disjoint_split(pool_size, s, n_tune, n_cal, n_test) for s in seeds}

    hg = cfg["hyperparameter_grids"]
    raps_grid = [{"k_reg": int(k), "lam": float(l)} for k in hg["raps"]["k_reg"] for l in hg["raps"]["lam"]]
    saps_grid = [{"lam": float(l)} for l in hg["saps"]["lam"]]
    mea_lam_grid = [float(l) for l in hg["mea_saps"]["lam"]]
    mea_beta_grid = [float(b) for b in hg["mea_saps"]["beta"]]
    mea_gamma_grid = [float(g) for g in hg["mea_saps"]["gamma"]]

    # ========================
    # Expansion A.1: Temperature Scaling Sweep
    # ========================
    logger.info("Running Expansion A.1: Temperature miscalibration spectrum...")
    temp_models = [("resnet56", "ResNet-56"), ("vgg16_bn", "VGG-16-BN")]
    temp_labels = ["0.3", "0.5", "1.0", "1.5", "2.5", "T_TS"]
    temp_rows: list[dict[str, Any]] = []

    for m_key, disp in temp_models:
        logits, labels, _ = load_cached_logits(PROJECT_ROOT / "data" / "cached_logits" / f"cifar100_{m_key}.npz")
        for t_lbl in temp_labels:
            for seed in seeds:
                sp = splits_by_seed[seed]
                idx_tune, idx_cal, idx_test = sp["tune"], sp["cal"], sp["test"]
                if t_lbl == "T_TS":
                    t_val = fit_temperature_on_tune(logits[idx_tune], labels[idx_tune])
                else:
                    t_val = float(t_lbl)
                probs = softmax_np(logits / t_val)
                ece_val = expected_calibration_error(probs[idx_test], labels[idx_test], n_bins=15)
                nll_val = negative_log_likelihood(probs[idx_test], labels[idx_test])

                for m_name, grid in [("LAC", []), ("APS", []), ("RAPS", raps_grid), ("SAPS", saps_grid)]:
                    bp, _ = tune_hyperparams_inner(
                        probs[idx_tune], labels[idx_tune], idx_tune, m_name, alpha, seed, grid, n_inner_splits, pool_size
                    )
                    _, ps = fit_and_predict_split(
                        probs[idx_cal], labels[idx_cal], idx_cal, probs[idx_test], idx_test, m_name, alpha, seed, bp, pool_size
                    )
                    met = evaluate_prediction_sets(ps, labels[idx_test], probs[idx_test], alpha, min_stratum)
                    temp_rows.append({
                        "dataset": "cifar100", "model_key": m_key, "display_name": disp,
                        "temp_label": t_lbl, "temperature": t_val, "alpha": alpha, "seed": seed,
                        "method": m_name, "ece": ece_val, "nll": nll_val, **met,
                    })
                for m_name, eta_val in [("MEA-SAPS(eta=0.0)", 0.0), ("MEA-SAPS(eta=0.5)", 0.5)]:
                    bp, hs = tune_mea_saps_inner(
                        probs[idx_tune], labels[idx_tune], idx_tune, alpha, seed,
                        mea_lam_grid, mea_beta_grid, mea_gamma_grid, eta=eta_val,
                        n_inner_splits=n_inner_splits, pool_size=pool_size, min_stratum_size=min_stratum,
                    )
                    _, ps = fit_and_predict_split(
                        probs[idx_cal], labels[idx_cal], idx_cal, probs[idx_test], idx_test,
                        "MEA-SAPS", alpha, seed, bp, pool_size, h_stats_tune=hs,
                    )
                    met = evaluate_prediction_sets(ps, labels[idx_test], probs[idx_test], alpha, min_stratum)
                    temp_rows.append({
                        "dataset": "cifar100", "model_key": m_key, "display_name": disp,
                        "temp_label": t_lbl, "temperature": t_val, "alpha": alpha, "seed": seed,
                        "method": m_name, "ece": ece_val, "nll": nll_val, **met,
                    })
        logger.info("Finished temperature sweep for %s", disp)

    df_temp = agg_table(
        pd.DataFrame(temp_rows),
        ["dataset", "model_key", "display_name", "temp_label", "alpha", "method"],
        ["temperature", "ece", "nll", "coverage", "apss", "escv", "sscv", "wccg_conf", "empty_rate"],
    )
    df_temp.to_csv(tables_dir / "stress_temperature_sweep.csv", index=False, encoding="utf-8")

    # ========================
    # Expansion A.2: Real GPU Corruption Shift
    # ========================
    logger.info("Running Expansion A.2: Real GPU CIFAR-100 corruption shift...")
    corr_models = [
        ("resnet56", "cifar100_resnet56", "ResNet-56"),
        ("repvgg_a2", "cifar100_repvgg_a2", "RepVGG-A2"),
    ]
    corruptions = cfg["stress_tests"]["corruptions"]
    corr_logits = extract_corrupted_logits(cfg, corr_models, corruptions)

    corr_rows: list[dict[str, Any]] = []
    conds = [("clean", 0)] + [(c["name"], int(s)) for c in corruptions for s in c["severities"]]

    for m_key, _, disp in corr_models:
        clean_logits, clean_labels = corr_logits[(m_key, "clean", 0)]
        clean_probs = softmax_np(clean_logits)

        for cn, sev in conds:
            sh_logits, sh_labels = corr_logits[(m_key, cn, sev)]
            sh_probs = softmax_np(sh_logits)
            sh_acc = float(np.mean(np.argmax(sh_probs, axis=1) == sh_labels))
            sh_ece = expected_calibration_error(sh_probs, sh_labels, n_bins=15)

            regimes = ["clean_cal_to_shifted_test"]
            if cn != "clean":
                regimes.append("mixed_cal_to_shifted_test")

            for regime in regimes:
                for seed in seeds:
                    sp = splits_by_seed[seed]
                    idx_tune, idx_cal, idx_test = sp["tune"], sp["cal"], sp["test"]
                    if regime == "clean_cal_to_shifted_test":
                        p_cal, y_cal = clean_probs[idx_cal], clean_labels[idx_cal]
                    else:
                        # 50% clean + 50% corrupted calibration pool (strictly on D_cal)
                        p_cal = clean_probs[idx_cal].copy()
                        half = len(idx_cal) // 2
                        p_cal[half:] = sh_probs[idx_cal[half:]]
                        y_cal = sh_labels[idx_cal]
                    p_test, y_test = sh_probs[idx_test], sh_labels[idx_test]

                    for m_name, grid in [("LAC", []), ("APS", []), ("RAPS", raps_grid), ("SAPS", saps_grid)]:
                        bp, _ = tune_hyperparams_inner(
                            clean_probs[idx_tune], clean_labels[idx_tune], idx_tune,
                            m_name, alpha, seed, grid, n_inner_splits, pool_size,
                        )
                        _, ps = fit_and_predict_split(
                            p_cal, y_cal, idx_cal, p_test, idx_test, m_name, alpha, seed, bp, pool_size
                        )
                        met = evaluate_prediction_sets(ps, y_test, p_test, alpha, min_stratum)
                        corr_rows.append({
                            "dataset": "cifar100", "model_key": m_key, "display_name": disp,
                            "corruption": cn, "severity": sev, "regime": regime,
                            "alpha": alpha, "seed": seed, "method": m_name,
                            "shifted_acc": sh_acc, "shifted_ece": sh_ece, **met,
                        })
                    for m_name, eta_val in [("MEA-SAPS(eta=0.0)", 0.0), ("MEA-SAPS(eta=0.5)", 0.5)]:
                        bp, hs = tune_mea_saps_inner(
                            clean_probs[idx_tune], clean_labels[idx_tune], idx_tune, alpha, seed,
                            mea_lam_grid, mea_beta_grid, mea_gamma_grid, eta=eta_val,
                            n_inner_splits=n_inner_splits, pool_size=pool_size, min_stratum_size=min_stratum,
                        )
                        _, ps = fit_and_predict_split(
                            p_cal, y_cal, idx_cal, p_test, idx_test,
                            "MEA-SAPS", alpha, seed, bp, pool_size, h_stats_tune=hs,
                        )
                        met = evaluate_prediction_sets(ps, y_test, p_test, alpha, min_stratum)
                        corr_rows.append({
                            "dataset": "cifar100", "model_key": m_key, "display_name": disp,
                            "corruption": cn, "severity": sev, "regime": regime,
                            "alpha": alpha, "seed": seed, "method": m_name,
                            "shifted_acc": sh_acc, "shifted_ece": sh_ece, **met,
                        })
        logger.info("Finished corruption shift evaluation for %s", disp)

    df_corr = agg_table(
        pd.DataFrame(corr_rows),
        ["dataset", "model_key", "display_name", "corruption", "severity", "regime", "alpha", "method"],
        ["shifted_acc", "shifted_ece", "coverage", "apss", "escv", "sscv", "empty_rate"],
    )
    df_corr.to_csv(tables_dir / "stress_corruption_shift.csv", index=False, encoding="utf-8")
    logger.info("Round 02 stress tests complete in %.2fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
