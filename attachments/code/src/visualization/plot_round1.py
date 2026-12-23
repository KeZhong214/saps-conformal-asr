"""Publication-grade dual-encoded visualization for Round 1 SAPS reproduction.

Generates both 300 DPI PNG and vector PDF:
- results/figures/fig1_miscalibration_motivation.(png|pdf)
- results/figures/fig2_repro_saps_main.(png|pdf)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conformal.scores import softmax_np
from src.data.vision_loader import load_cached_logits
from src.evaluation.metrics import reliability_diagram_bins, topk_accuracy


def configure_style() -> None:
    """Configure publication styling with crisp Chinese/English font fallbacks."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#DDDDDD",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "axes.axisbelow": True,
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# Dual-encoded palettes (colorblind-friendly Okabe-Ito + marker + linestyle + hatch)
MODEL_STYLES = {
    "resnet56": {"color": "#0072B2", "marker": "o", "ls": "-", "label": "ResNet-56"},
    "vgg16_bn": {"color": "#D55E00", "marker": "s", "ls": "--", "label": "VGG-16-BN"},
    "repvgg_a2": {"color": "#009E73", "marker": "^", "ls": "-.", "label": "RepVGG-A2"},
    "mobilenetv2_x1_0": {"color": "#CC79A7", "marker": "D", "ls": ":", "label": "MobileNetV2"},
}

METHOD_STYLES = {
    "LAC": {"color": "#56B4E9", "marker": "o", "ls": ":", "hatch": "\\\\", "edgecolor": "#1F4E79"},
    "APS": {"color": "#D55E00", "marker": "s", "ls": "--", "hatch": "///", "edgecolor": "#6E2C00"},
    "RAPS": {"color": "#009E73", "marker": "^", "ls": "-.", "hatch": "..", "edgecolor": "#004D38"},
    "SAPS": {"color": "#0072B2", "marker": "D", "ls": "-", "hatch": "xx", "edgecolor": "#002B45"},
}


def save_both(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig1_miscalibration(cfg: dict, stats_df: pd.DataFrame, fig_dir: Path) -> None:
    logits_dir = PROJECT_ROOT / "data" / "cached_logits"
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)

    # Panel (a): CIFAR-100 Reliability Diagrams
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#444444", ls="--", lw=1.2, label="理想校准 (y = x)", zorder=1)
    models = cfg["vision_benchmarks"]["cifar100"]["models"]
    for m_cfg in models:
        mk = m_cfg["key"]
        logits, labels, _ = load_cached_logits(logits_dir / f"cifar100_{mk}.npz")
        probs = softmax_np(logits)
        bins = reliability_diagram_bins(probs, labels, n_bins=15)
        valid = bins["counts"] >= 15
        row_s = stats_df[(stats_df["dataset"] == "cifar100") & (stats_df["model_key"] == mk)].iloc[0]
        st = MODEL_STYLES[mk]
        ax.plot(
            bins["confidences"][valid],
            bins["accuracies"][valid],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=1.8,
            markersize=5.2,
            label=f"{st['label']} (ECE={row_s['ece']:.3f})",
            zorder=3,
        )
    ax.set_xlim(0.15, 1.01)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("平均预测置信度 (Confidence)")
    ax.set_ylabel("实际准确率 (Accuracy)")
    ax.set_title("(a) CIFAR-100 可靠性校准曲线 (15-bin)")
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Top-k cumulative accuracy (ranking signal motivation)
    ax = axes[1]
    ks = list(range(1, 16))
    for m_cfg in models:
        mk = m_cfg["key"]
        logits, labels, _ = load_cached_logits(logits_dir / f"cifar100_{mk}.npz")
        probs = softmax_np(logits)
        accs = [topk_accuracy(probs, labels, k=k) for k in ks]
        st = MODEL_STYLES[mk]
        ax.plot(
            ks,
            accs,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=1.8,
            markersize=4.8,
            label=f"{st['label']} (Top-5={accs[4]*100:.1f}%)",
        )
    ax.axhline(0.90, color="#666666", ls=":", lw=1.1, label="目标覆盖率 1−α = 0.90")
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_ylim(0.68, 0.99)
    ax.set_xlabel("排序截断位置 k (Top-k)")
    ax.set_ylabel("累积命中率 (Top-k Accuracy)")
    ax.set_title("(b) CIFAR-100 Top-k 标签排序累积准确率")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel (c): ECE comparison across CIFAR-100 and CIFAR-10
    ax = axes[2]
    x = np.arange(len(models))
    width = 0.36
    c100_ece = [
        float(stats_df[(stats_df["dataset"] == "cifar100") & (stats_df["model_key"] == m["key"])]["ece"].iloc[0])
        for m in models
    ]
    c10_ece = [
        float(stats_df[(stats_df["dataset"] == "cifar10") & (stats_df["model_key"] == m["key"])]["ece"].iloc[0])
        for m in models
    ]
    b1 = ax.bar(
        x - width / 2, c100_ece, width, label="CIFAR-100 (100类)",
        color="#D55E00", edgecolor="#6E2C00", hatch="///", linewidth=0.8
    )
    b2 = ax.bar(
        x + width / 2, c10_ece, width, label="CIFAR-10 (10类)",
        color="#0072B2", edgecolor="#002B45", hatch="..", linewidth=0.8
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.0025, f"{h:.3f}",
                ha="center", va="bottom", fontsize=7.6, rotation=0
            )
    ax.set_xticks(x)
    ax.set_xticklabels([m["display_name"] for m in models], rotation=12, ha="right")
    ax.set_ylabel("期望校准误差 (15-bin ECE)")
    ax.set_ylim(0, max(c100_ece) * 1.24)
    ax.set_title("(c) 不同数据集与骨干网络的失校准程度")
    ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "深度分类器概率失校准与标签排序信息动机验证（chenyaofo/pytorch-cifar-models）",
        fontsize=12.8, fontweight="bold", y=1.06
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10, rect=(0, 0, 1, 0.95))
    save_both(fig, fig_dir / "fig1_miscalibration_motivation")


def plot_fig2_repro_saps_main(
    cfg: dict, main_df: pd.DataFrame, sweep_df: pd.DataFrame, fig_dir: Path
) -> None:
    models = cfg["vision_benchmarks"]["cifar100"]["models"]
    model_keys = [m["key"] for m in models]
    model_labels = [m["display_name"] for m in models]
    methods = ["LAC", "APS", "RAPS", "SAPS"]

    c100_main = main_df[(main_df["dataset"] == "cifar100") & (np.isclose(main_df["alpha"], 0.10))]
    c100_sweep = sweep_df[sweep_df["dataset"] == "cifar100"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    x = np.arange(len(model_keys))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(methods))

    # Panel (a): APSS grouped bars (CIFAR-100, alpha=0.10)
    ax = axes[0, 0]
    for i, m in enumerate(methods):
        sub = c100_main[c100_main["method"] == m].set_index("model_key").loc[model_keys]
        st = METHOD_STYLES[m]
        heights = sub["apss_mean"].to_numpy()
        errs = sub["apss_std"].to_numpy()
        bars = ax.bar(
            x + offsets[i],
            heights,
            width,
            yerr=errs,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=m,
            color=st["color"],
            edgecolor=st["edgecolor"],
            hatch=st["hatch"],
            linewidth=0.8,
        )
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + err + 0.25, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.2, rotation=0
            )
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("平均预测集规模 APSS ↓")
    ax.set_ylim(0, float((c100_main["apss_mean"] + c100_main["apss_std"]).max()) * 1.24)
    ax.set_title("(a) CIFAR-100 四模型 APSS 对比 (α = 0.10)")
    ax.legend(loc="upper left", ncol=4, fontsize=8.3)

    # Panel (b): ESCV grouped bars (CIFAR-100, alpha=0.10, non-empty j >= 1)
    ax = axes[0, 1]
    escv_ymax = max(0.35, float((c100_main["escv_mean"] + c100_main["escv_std"]).max()) * 1.28)
    label_pad = escv_ymax * 0.022
    for i, m in enumerate(methods):
        sub = c100_main[c100_main["method"] == m].set_index("model_key").loc[model_keys]
        st = METHOD_STYLES[m]
        heights = sub["escv_mean"].to_numpy()
        errs = sub["escv_std"].to_numpy()
        bars = ax.bar(
            x + offsets[i],
            heights,
            width,
            yerr=errs,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=m,
            color=st["color"],
            edgecolor=st["edgecolor"],
            hatch=st["hatch"],
            linewidth=0.8,
        )
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + err + label_pad, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.0, rotation=0
            )
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("逐规模覆盖违背度 ESCV (j ≥ 1) ↓")
    ax.set_ylim(0, escv_ymax)
    ax.set_title("(b) CIFAR-100 四模型 ESCV 对比 (α = 0.10, 非空分层)")
    ax.legend(loc="upper left", ncol=4, fontsize=8.3)

    # Panel (c): APSS vs alpha sweep (mean across 4 CIFAR-100 backbones)
    ax = axes[1, 0]
    alphas = sorted(c100_sweep["alpha"].unique())
    for m in methods:
        grp = c100_sweep[c100_sweep["method"] == m].groupby("alpha")["apss_mean"]
        means = grp.mean().loc[alphas].to_numpy()
        stds = grp.std().loc[alphas].to_numpy()
        st = METHOD_STYLES[m]
        ax.plot(
            alphas, means,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=2.0, markersize=6.5, label=m,
        )
        ax.fill_between(alphas, means - stds, means + stds, color=st["color"], alpha=0.12)
    ax.set_xticks(alphas)
    ax.set_xlabel("显著性水平 α")
    ax.set_ylabel("四模型平均 APSS ↓")
    ax.set_title("(c) CIFAR-100 α 扫描：预测集规模变化（阴影为模型间标准差）")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)

    # Panel (d): Marginal coverage vs target 1 - alpha (mean across 4 CIFAR-100 backbones)
    ax = axes[1, 1]
    targets = [1.0 - a for a in alphas]
    ax.plot(alphas, targets, color="#222222", ls="--", lw=1.4, label="理论目标 1 − α", zorder=1)
    for m in methods:
        grp = c100_sweep[c100_sweep["method"] == m].groupby("alpha")["coverage_mean"]
        means = grp.mean().loc[alphas].to_numpy()
        st = METHOD_STYLES[m]
        ax.plot(
            alphas, means,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=1.9, markersize=6.2, label=m, zorder=3,
        )
    ax.set_xticks(alphas)
    ax.set_xlabel("显著性水平 α")
    ax.set_ylabel("实测边际覆盖率 (Marginal Coverage)")
    ax.set_title("(d) CIFAR-100 有限样本边际覆盖率验证")
    ax.legend(loc="upper right", ncol=2, fontsize=8.3)

    fig.suptitle(
        "ICML 2024《SAPS》核心实验复现（CIFAR-100, 10 随机种子严格互斥切分: 1000/4000/5000）",
        fontsize=12.8, fontweight="bold", y=0.99
    )
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.10, rect=(0, 0, 1, 0.955))
    save_both(fig, fig_dir / "fig2_repro_saps_main")


def main() -> None:
    configure_style()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    tables_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"

    stats_df = pd.read_csv(tables_dir / "backbone_calibration_stats.csv")
    main_df = pd.read_csv(tables_dir / "repro_cifar_main_summary.csv")
    sweep_df = pd.read_csv(tables_dir / "repro_cifar_alpha_sweep.csv")

    plot_fig1_miscalibration(cfg, stats_df, fig_dir)
    plot_fig2_repro_saps_main(cfg, main_df, sweep_df, fig_dir)
    print(f"Generated figures under {fig_dir}:")
    for p in sorted(fig_dir.glob("fig[12]*")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
