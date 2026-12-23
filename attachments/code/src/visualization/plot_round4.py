"""Publication-grade dual-encoded Fig 7 for Round 04 deep-research multi-route benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def configure_style() -> None:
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
            "font.size": 9.6,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 7.6,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CCCCCC",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


ROUTE_STYLES = {
    "LAC": {"color": "#56B4E9", "marker": "o", "hatch": "\\\\", "ec": "#1F4E79", "short": "LAC"},
    "APS": {"color": "#D55E00", "marker": "s", "hatch": "///", "ec": "#6E2C00", "short": "APS"},
    "RAPS": {"color": "#009E73", "marker": "^", "hatch": "..", "ec": "#004D38", "short": "RAPS"},
    "SAPS": {"color": "#0072B2", "marker": "D", "hatch": "xx", "ec": "#002B45", "short": "SAPS"},
    "MEA-SAPS(eta=0.5)": {"color": "#CC79A7", "marker": "P", "hatch": "oo", "ec": "#63284A", "short": "MEA(0.5)"},
    "RC-SAPS": {"color": "#E69F00", "marker": "v", "hatch": "++", "ec": "#7A5200", "short": "RC-SAPS"},
    "RC-MEA-SAPS": {"color": "#8C564B", "marker": "<", "hatch": "--", "ec": "#4A2C26", "short": "RC-MEA"},
    "ConfTS-SAPS": {"color": "#17BECF", "marker": ">", "hatch": "//", "ec": "#0A5962", "short": "ConfTS"},
    "Entmax-SAPS": {"color": "#7F7F7F", "marker": "h", "hatch": "||", "ec": "#333333", "short": "Entmax"},
    "Clustered-SAPS": {"color": "#BCBD22", "marker": "p", "hatch": "XX", "ec": "#5C5C0E", "short": "Clustered"},
    "ConfTS-RC-MEA-SAPS": {"color": "#000000", "marker": "*", "hatch": "**", "ec": "#000000", "short": "Fusion"},
}


def plot_fig7(df: pd.DataFrame, out_base: Path) -> None:
    c100 = df[(df["dataset"] == "cifar100") & (np.isclose(df["alpha"], 0.10))]
    models = ["resnet56", "vgg16_bn", "repvgg_a2", "mobilenetv2_x1_0"]
    model_names = ["ResNet-56", "VGG-16-BN", "RepVGG-A2", "MobileNetV2"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), constrained_layout=True)

    # Panel (a): 4-backbone APSS comparison for all 8 core/new SAPS-family routes
    ax = axes[0]
    a_methods = [
        "SAPS", "MEA-SAPS(eta=0.5)", "RC-SAPS", "RC-MEA-SAPS",
        "ConfTS-SAPS", "Entmax-SAPS", "Clustered-SAPS", "ConfTS-RC-MEA-SAPS",
    ]
    x = np.arange(len(models))
    w = 0.104
    offs = np.linspace(-3.5 * w, 3.5 * w, len(a_methods))
    max_apss = 0.0
    for i, m in enumerate(a_methods):
        sub = c100[c100["method"] == m].set_index("model_key").loc[models]
        vals = sub["apss_mean"].to_numpy()
        max_apss = max(max_apss, float(vals.max()))
        st = ROUTE_STYLES[m]
        ax.bar(
            x + offs[i], vals, w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.65,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel("平均预测集规模 APSS ↓")
    ax.set_ylim(0, max_apss * 1.28)
    ax.set_title("(a) CIFAR-100 四骨干多路线 APSS (α = 0.10)")
    ax.legend(loc="upper center", ncol=4, fontsize=6.9)

    # Panel (b): 4-model average High-Conf Singleton Rate vs WCCG_class (horizontal dual-axis or clean scatter)
    ax = axes[1]
    all_methods = list(ROUTE_STYLES.keys())
    short_lbls = [ROUTE_STYLES[m]["short"] for m in all_methods]
    hc_vals = [float(c100[c100["method"] == m]["highconf_singleton_rate_mean"].mean()) for m in all_methods]
    wc_vals = [float(c100[c100["method"] == m]["wccg_class_mean"].mean()) for m in all_methods]
    ym = np.arange(len(all_methods))
    hb = 0.37
    ax.barh(ym - hb / 2, hc_vals, hb, label="高置信单点集率 ↑", color="#0072B2", edgecolor="#002B45", hatch="///", linewidth=0.7)
    ax.barh(ym + hb / 2, wc_vals, hb, label="最差类别缺口 WCCG_class ↓", color="#D55E00", edgecolor="#6E2C00", hatch="..", linewidth=0.7)
    ax.set_yticks(ym)
    ax.set_yticklabels(short_lbls, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("指标数值 (0–1)")
    ax.set_xlim(0, max(hc_vals + wc_vals) * 1.18)
    ax.set_title("(b) 单点集恢复率 ↑ 与类别公平性缺口 ↓")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel (c): (APSS, ESCV) Pareto Frontier across competitive region + APS callout
    ax = axes[2]
    zoom_methods = [m for m in all_methods if m != "APS"]
    xs, ys = [], []
    # Automatic clean label spacing with custom offsets refined by rank
    pts = []
    for m in zoom_methods:
        sub = c100[c100["method"] == m]
        mx = float(sub["apss_mean"].mean())
        my = float(sub["escv_mean"].mean())
        pts.append((m, mx, my))
        xs.append(mx)
        ys.append(my)
        st = ROUTE_STYLES[m]
        sz = 150 if m == "ConfTS-RC-MEA-SAPS" else (115 if m in ("RC-MEA-SAPS", "ConfTS-SAPS", "Entmax-SAPS", "MEA-SAPS(eta=0.5)") else 85)
        ax.scatter(
            mx, my, s=sz, color=st["color"], marker=st["marker"],
            edgecolor="#111111", linewidth=0.9, zorder=4, label=st["short"],
        )

    # Sort by y and place strictly inside axes with generous margins (left points -> left, right points -> right)
    pts_sorted = sorted(pts, key=lambda t: t[2])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    ax.set_xlim(2.38, 3.55)
    ax.set_ylim(0.154, 0.302)

    left_pts = [p for p in pts_sorted if p[1] <= 2.86]
    right_pts = [p for p in pts_sorted if p[1] > 2.86]
    left_ys = np.linspace(0.174, 0.285, len(left_pts)) if left_pts else []
    right_ys = np.linspace(0.188, 0.286, len(right_pts)) if right_pts else []

    for (m, mx, my), ty in zip(left_pts, left_ys):
        st = ROUTE_STYLES[m]
        ax.annotate(
            f"{st['short']}\n({mx:.2f}, {my:.3f})",
            xy=(mx, my), xytext=(2.66, ty),
            ha="right", va="center", fontsize=6.6,
            fontweight="bold" if m in ("ConfTS-RC-MEA-SAPS", "RC-MEA-SAPS", "ConfTS-SAPS") else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
        )
    for (m, mx, my), ty in zip(right_pts, right_ys):
        st = ROUTE_STYLES[m]
        ax.annotate(
            f"{st['short']}\n({mx:.2f}, {my:.3f})",
            xy=(mx, my), xytext=(3.22, ty),
            ha="left", va="center", fontsize=6.6,
            fontweight="bold" if m in ("ConfTS-RC-MEA-SAPS", "RC-MEA-SAPS", "Entmax-SAPS") else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
        )

    aps_x = float(c100[c100["method"] == "APS"]["apss_mean"].mean())
    aps_y = float(c100[c100["method"] == "APS"]["escv_mean"].mean())
    ax.text(
        0.50, 0.03,
        f"注：APS 离群基准 → (APSS={aps_x:.2f}, ESCV={aps_y:.3f})",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=6.9, color="#6E2C00",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF0E6", "edgecolor": "#D55E00", "lw": 0.8},
    )
    ax.set_xlabel("四模型平均 APSS ↓")
    ax.set_ylabel("四模型平均 ESCV (j ≥ 1) ↓")
    ax.set_title("(c) 多路线 (APSS, ESCV) 帕累托全景")

    fig.suptitle(
        "Round 04 深度文献调研多路线改进算法横向对比基准（CIFAR-100, α = 0.10, 10 种子严格零泄漏）",
        fontsize=12.6, fontweight="bold", y=1.05
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10, rect=(0, 0, 1, 0.94))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    configure_style()
    df = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "round4_multi_route_comparison.csv")
    out_base = PROJECT_ROOT / "results" / "figures" / "fig7_deep_research_multi_route_benchmark"
    plot_fig7(df, out_base)
    print(f"Generated {out_base.with_suffix('.png').name} & .pdf")


if __name__ == "__main__":
    main()
