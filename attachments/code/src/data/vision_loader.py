"""CIFAR-10 / CIFAR-100 dataset loading, pretrained backbone inference, and logit caching."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from src.conformal.scores import softmax_np
from src.evaluation.metrics import (
    expected_calibration_error,
    mean_normalized_entropy,
    negative_log_likelihood,
    topk_accuracy,
)

logger = logging.getLogger(__name__)

# Official normalization statistics of chenyaofo/pytorch-cifar-models
CIFAR_NORMALIZATION: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "cifar10": (
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
    ),
    "cifar100": (
        (0.5070, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2761),
    ),
}

# Sanity thresholds for pretrained CIFAR backbones
MIN_EXPECTED_TOP1: dict[str, float] = {
    "cifar10": 0.90,
    "cifar100": 0.68,
}


def get_cifar_test_dataset(
    dataset_name: str,
    cache_dir: Path,
) -> torchvision.datasets.VisionDataset:
    """Load CIFAR-10 or CIFAR-100 test set with exact official hub normalization."""
    ds_key = dataset_name.lower()
    if ds_key not in CIFAR_NORMALIZATION:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")
    mean, std = CIFAR_NORMALIZATION[ds_key]
    transform = T.Compose([T.ToTensor(), T.Normalize(mean=mean, std=std)])
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ds_key == "cifar10":
        return torchvision.datasets.CIFAR10(
            root=str(cache_dir), train=False, transform=transform, download=True
        )
    return torchvision.datasets.CIFAR100(
        root=str(cache_dir), train=False, transform=transform, download=True
    )


def _train_local_cifar_resnet18(
    dataset_name: str,
    cache_dir: Path,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 128,
) -> nn.Module:
    """Fallback trainer: CIFAR-adapted ResNet-18 with AMP on local GPU."""
    ds_key = dataset_name.lower()
    mean, std = CIFAR_NORMALIZATION[ds_key]
    num_classes = 10 if ds_key == "cifar10" else 100
    train_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )
    if ds_key == "cifar10":
        train_ds = torchvision.datasets.CIFAR10(
            root=str(cache_dir), train=True, transform=train_tf, download=True
        )
    else:
        train_ds = torchvision.datasets.CIFAR100(
            root=str(cache_dir), train=True, transform=train_tf, download=True
        )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    for ep in range(epochs):
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(imgs)
                loss = criterion(out, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
    model.eval()
    return model


def load_pretrained_backbone(
    hub_repo: str,
    hub_name: str,
    hub_cache_dir: Path,
    dataset_name: str,
    data_cache_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """Load pretrained CIFAR model from torch.hub, with local GPU fallback if download fails."""
    hub_cache_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(hub_cache_dir))
    try:
        model = torch.hub.load(
            hub_repo, hub_name, pretrained=True, trust_repo=True, skip_validation=True
        )
        model = model.to(device)
        model.eval()
        return model, "torch_hub"
    except Exception as exc:
        logger.warning(
            "torch.hub.load(%s, %s) failed (%s); falling back to local GPU ResNet-18 training.",
            hub_repo,
            hub_name,
            exc,
        )
        model = _train_local_cifar_resnet18(dataset_name, data_cache_dir, device)
        return model, "local_fallback_resnet18"


@torch.no_grad()
def extract_logits(
    model: nn.Module,
    dataset: torchvision.datasets.VisionDataset,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic evaluation inference and collect raw logits and labels."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    model.eval()
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(targets.numpy().astype(np.int64))
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def load_cached_logits(npz_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load cached logits, labels, and metadata from an .npz archive."""
    with np.load(npz_path, allow_pickle=False) as data:
        logits = data["logits"].astype(np.float64)
        labels = data["labels"].astype(np.int64)
        meta = {
            "dataset": str(data["dataset"].item()),
            "model_key": str(data["model_key"].item()),
            "display_name": str(data["display_name"].item()),
            "hub_name": str(data["hub_name"].item()),
            "source": str(data["source"].item()),
            "norm_mean": data["norm_mean"].tolist(),
            "norm_std": data["norm_std"].tolist(),
        }
    return logits, labels, meta


def compute_backbone_stats(
    logits: np.ndarray,
    labels: np.ndarray,
    dataset_name: str,
    model_cfg: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    """Compute calibration and accuracy diagnostics for a backbone on the full test set."""
    probs = softmax_np(logits)
    top1 = topk_accuracy(probs, labels, k=1)
    top5 = topk_accuracy(probs, labels, k=5)
    ece_val = expected_calibration_error(probs, labels, n_bins=15)
    nll_val = negative_log_likelihood(probs, labels)
    mean_msp = float(np.mean(np.max(probs, axis=1)))
    mean_norm_ent = mean_normalized_entropy(probs)
    return {
        "dataset": dataset_name,
        "model_key": model_cfg["key"],
        "display_name": model_cfg["display_name"],
        "hub_name": model_cfg["hub_name"],
        "num_classes": int(logits.shape[1]),
        "n_samples": int(logits.shape[0]),
        "top1_acc": top1,
        "top5_acc": top5,
        "ece": ece_val,
        "nll": nll_val,
        "mean_msp": mean_msp,
        "mean_norm_entropy": mean_norm_ent,
        "source": source,
    }


def ensure_cached_logits(
    cfg: dict[str, Any],
    project_root: Path,
    force_recompute: bool = False,
) -> list[dict[str, Any]]:
    """Ensure all configured CIFAR-100 and CIFAR-10 backbone logits are extracted and cached."""
    device_str = cfg.get("device", "cuda")
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    data_cache_dir = project_root / "data" / "torchvision_cache"
    hub_cache_dir = project_root / "data" / "torch_hub_cache"
    logits_dir = project_root / "data" / "cached_logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    stats_rows: list[dict[str, Any]] = []
    for ds_name, ds_cfg in cfg["vision_benchmarks"].items():
        ds_key = ds_name.lower()
        mean, std = CIFAR_NORMALIZATION[ds_key]
        test_ds = None
        for model_cfg in ds_cfg["models"]:
            m_key = model_cfg["key"]
            npz_path = logits_dir / f"{ds_key}_{m_key}.npz"
            if npz_path.exists() and not force_recompute:
                logits, labels, meta = load_cached_logits(npz_path)
                source = meta["source"]
                probs_chk = softmax_np(logits)
                acc_chk = topk_accuracy(probs_chk, labels, k=1)
                if acc_chk < MIN_EXPECTED_TOP1[ds_key] and source == "torch_hub":
                    raise RuntimeError(
                        f"Cached {npz_path.name} has suspiciously low Top-1 acc={acc_chk:.4f}; "
                        f"expected >= {MIN_EXPECTED_TOP1[ds_key]:.2f}. Check normalization!"
                    )
            else:
                if test_ds is None:
                    test_ds = get_cifar_test_dataset(ds_key, data_cache_dir)
                model, source = load_pretrained_backbone(
                    hub_repo=ds_cfg["hub_repo"],
                    hub_name=model_cfg["hub_name"],
                    hub_cache_dir=hub_cache_dir,
                    dataset_name=ds_key,
                    data_cache_dir=data_cache_dir,
                    device=device,
                )
                logits_f32, labels = extract_logits(model, test_ds, device=device, batch_size=256)
                logits = logits_f32.astype(np.float64)
                probs_chk = softmax_np(logits)
                acc_chk = topk_accuracy(probs_chk, labels, k=1)
                if acc_chk < MIN_EXPECTED_TOP1[ds_key]:
                    raise RuntimeError(
                        f"Model {ds_key}/{m_key} ({source}) achieved suspiciously low "
                        f"Top-1 acc={acc_chk:.4f} (< {MIN_EXPECTED_TOP1[ds_key]:.2f}). "
                        f"Verify normalization mean={mean}, std={std}!"
                    )
                np.savez_compressed(
                    npz_path,
                    logits=logits_f32,
                    labels=labels.astype(np.int64),
                    dataset=np.array(ds_key),
                    model_key=np.array(m_key),
                    display_name=np.array(model_cfg["display_name"]),
                    hub_name=np.array(model_cfg["hub_name"]),
                    source=np.array(source),
                    norm_mean=np.array(mean, dtype=np.float64),
                    norm_std=np.array(std, dtype=np.float64),
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            stats = compute_backbone_stats(logits, labels, ds_key, model_cfg, source)
            stats_rows.append(stats)
            logger.info(
                "[%s | %s | %s] Top1=%.2f%% Top5=%.2f%% ECE=%.4f NLL=%.4f MSP=%.4f Hnorm=%.4f",
                ds_key,
                model_cfg["display_name"],
                source,
                100.0 * stats["top1_acc"],
                100.0 * stats["top5_acc"],
                stats["ece"],
                stats["nll"],
                stats["mean_msp"],
                stats["mean_norm_entropy"],
            )
    return stats_rows
