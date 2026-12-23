"""Publication-grade dual-encoded visualizations for Round 02 (Figs 3-6)."""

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
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


STYLES = {
    "LAC": {"color": "#56B4E9", "marker": "o", "ls": ":", "hatch": "\\\\", "ec": "#1F4E79", "short": "LAC"},
    "APS": {"color": "#D55E00", "marker": "s", "ls": "--", "hatch": "///", "ec": "#6E2C00", "short": "APS"},
    "RAPS": {"color": "#009E73", "marker": "^", "ls": "-.", "hatch": "..", "ec": "#004D38", "short": "RAPS"},
    "SAPS": {"color": "#0072B2", "marker": "D", "ls": "-", "hatch": "xx", "ec": "#002B45", "short": "SAPS"},
    "MEA-SAPS(Margin-only)": {"color": "#999999", "marker": "v", "ls": "--", "hatch": "//", "ec": "#333333", "short": "Margin"},
    "MEA-SAPS(Entropy-only)": {"color": "#E69F00", "marker": "P", "ls": "-.", "hatch": "++", "ec": "#7A5200", "short": "Entropy"},
    "MEA-SAPS(eta=0.0)": {"color": "#CC79A7", "marker": "X", "ls": "-", "hatch": "oo", "ec": "#63284A", "short": "MEA(η=0)"},
    "MEA-SAPS(eta=0.5)": {"color": "#000000", "marker": "*", "ls": "-", "hatch": "**", "ec": "#000000", "short": "MEA(η=0.5)"},
}


def save_both(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_diagnosis(diag_df: pd.DataFrame, fig_dir: Path) -> None:
    """3-panel 4-backbone bottleneck diagnosis (WCCG/Q5 gap, hard-subset APSS, high-conf forced>=2)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), constrained_layout=True)
    models = ["resnet56", "vgg16_bn", "repvgg_a2", "mobilenetv2_x1_0"]
    model_names = ["ResNet-56", "VGG-16-BN", "RepVGG-A2", "MobileNetV2"]
    x = np.arange(len(models))
    w = 0.25
    offs = [-w, 0.0, w]

    # Panel (a): 4-backbone WCCG_conf (bars) + Q5 high-entropy gap (markers)
    ax = axes[0]
    m_a = ["SAPS", "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"]
    s_q5_vals = diag_df[(diag_df["method"] == "SAPS") & (diag_df["stratum"] == "Entropy_Q5")].set_index("model_key").loc[models]["cov_gap_mean"].to_numpy()
    m_q5_vals = diag_df[(diag_df["method"] == "MEA-SAPS(eta=0.5)") & (diag_df["stratum"] == "Entropy_Q5")].set_index("model_key").loc[models]["cov_gap_mean"].to_numpy()
    for i, m in enumerate(m_a):
        st = STYLES[m]
        sub_q5 = diag_df[(diag_df["method"] == m) & (diag_df["stratum"] == "Entropy_Q5")].set_index("model_key").loc[models]
        bars = ax.bar(
            x + offs[i], sub_q5["wccg_conf_mean"].to_numpy(), w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.75,
        )
        for bi, bar in enumerate(bars):
            h = bar.get_height()
            marker_top = h
            if m == "SAPS":
                marker_top = max(h, float(s_q5_vals[bi]))
            elif m == "MEA-SAPS(eta=0.5)":
                marker_top = max(h, float(m_q5_vals[bi]))
            ax.text(bar.get_x() + bar.get_width() / 2, marker_top + 0.006, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.plot(x - w, s_q5_vals, color="#002B45", marker="o", ls="none", markersize=5.2, label="Q5缺口(SAPS)", zorder=5)
    ax.plot(x + w, m_q5_vals, color="#D55E00", marker="*", ls="none", markersize=7.5, label="Q5缺口(MEA)", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel("最差置信度/高熵欠覆盖缺口 ↓")
    ax.set_ylim(0, max(float(diag_df["wccg_conf_mean"].max()), float(s_q5_vals.max())) * 1.30)
    ax.set_title("(a) 四骨干 WCCG_conf 与高熵 Q5 欠覆盖缺口")
    ax.legend(loc="upper left", ncol=2, fontsize=7.3)

    # Panel (b): 4-backbone hard-subset (Bimodal_Subset) APSS compression: APS vs SAPS vs MEA(eta=0.5)
    ax = axes[1]
    m_b = ["APS", "SAPS", "MEA-SAPS(eta=0.5)"]
    max_bm = 0.0
    for i, m in enumerate(m_b):
        st = STYLES[m]
        sub_bm = diag_df[(diag_df["method"] == m) & (diag_df["stratum"] == "Bimodal_Subset")].set_index("model_key").loc[models]
        vals = sub_bm["apss_mean"].to_numpy()
        max_bm = max(max_bm, float(vals.max()))
        bars = ax.bar(
            x + offs[i], vals, w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.75,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel("双峰混淆子集平均规模 APSS ↓")
    ax.set_ylim(0, max_bm * 1.24)
    ax.set_title("(b) 四骨干困难双峰子集预测集规模压缩")
    ax.legend(loc="upper right", ncol=3, fontsize=7.9)

    # Panel (c): 4-backbone high-confidence (pi_(1) > 0.99) forced |C(x)| >= 2 rate
    ax = axes[2]
    for i, m in enumerate(m_a):
        st = STYLES[m]
        sub_hc = diag_df[(diag_df["method"] == m) & (diag_df["stratum"] == "HighConf_p1_gt_099")].set_index("model_key").loc[models]
        vals = sub_hc["highconf_forced_ge2_mean"].to_numpy()
        bars = ax.bar(
            x + offs[i], vals, w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.75,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel(r"高置信样本 ($\pi_{(1)}>0.99$) 强制多标签率 ↓")
    ax.set_ylim(0, 1.22)
    ax.set_title("(c) 四骨干单点集坍塌率对比 (边界诚实披露)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.8)

    fig.suptitle(
        "CIFAR-100 全四骨干瓶颈诊断与 MEA-SAPS 改进边界分析（α = 0.10, 10 种子均值）",
        fontsize=12.6, fontweight="bold", y=1.05
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10, rect=(0, 0, 1, 0.94))
    save_both(fig, fig_dir / "fig3_saps_bottleneck_diagnosis")


def plot_fig4_ablation_pareto(main_df: pd.DataFrame, abl_df: pd.DataFrame, fig_dir: Path) -> None:
    c100_abl = abl_df[np.isclose(abl_df["alpha"], 0.10)]
    c100_main = main_df[(main_df["dataset"] == "cifar100") & (np.isclose(main_df["alpha"], 0.10))]
    abl_methods = [
        "SAPS", "MEA-SAPS(Margin-only)", "MEA-SAPS(Entropy-only)",
        "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)",
    ]
    short_names = [STYLES[m]["short"] for m in abl_methods]
    models = ["resnet56", "vgg16_bn", "repvgg_a2", "mobilenetv2_x1_0"]
    model_names = ["ResNet-56", "VGG-16-BN", "RepVGG-A2", "MobileNetV2"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), constrained_layout=True)

    # Panel (a): APSS ablation grouped by backbone
    x = np.arange(len(models))
    width = 0.16
    offsets = np.linspace(-2 * width, 2 * width, len(abl_methods))
    ax = axes[0]
    for i, m in enumerate(abl_methods):
        sub = c100_abl[c100_abl["method"] == m].set_index("model_key").loc[models]
        st = STYLES[m]
        ax.bar(
            x + offsets[i], sub["apss_mean"].to_numpy(), width,
            yerr=sub["apss_std"].to_numpy(), capsize=2.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#222222"},
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.75,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel("平均预测集规模 APSS ↓")
    ax.set_ylim(0, float((c100_abl["apss_mean"] + c100_abl["apss_std"]).max()) * 1.24)
    ax.set_title("(a) CIFAR-100 消融实验：APSS (α = 0.10)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6)

    # Panel (b): ESCV ablation grouped by backbone
    ax = axes[1]
    for i, m in enumerate(abl_methods):
        sub = c100_abl[c100_abl["method"] == m].set_index("model_key").loc[models]
        st = STYLES[m]
        ax.bar(
            x + offsets[i], sub["escv_mean"].to_numpy(), width,
            yerr=sub["escv_std"].to_numpy(), capsize=2.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#222222"},
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.75,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylabel("逐规模覆盖违背度 ESCV (j ≥ 1) ↓")
    ax.set_ylim(0, float((c100_abl["escv_mean"] + c100_abl["escv_std"]).max()) * 1.28)
    ax.set_title("(b) CIFAR-100 消融实验：ESCV (α = 0.10)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6)

    # Panel (c): APSS - ESCV Pareto scatter zoomed into competitive region + APS callout
    ax = axes[2]
    zoom_methods = ["LAC", "RAPS", "SAPS", "MEA-SAPS(Margin-only)", "MEA-SAPS(Entropy-only)", "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"]
    combined = pd.concat([c100_main, c100_abl], ignore_index=True).drop_duplicates(subset=["model_key", "method"])
    label_offsets = {
        "LAC": (10, -14),
        "RAPS": (10, 4),
        "SAPS": (26, 22),
        "MEA-SAPS(Margin-only)": (-78, 28),
        "MEA-SAPS(Entropy-only)": (-86, -26),
        "MEA-SAPS(eta=0.0)": (32, -2),
        "MEA-SAPS(eta=0.5)": (26, -28),
    }
    for m in zoom_methods:
        sub = combined[combined["method"] == m]
        if sub.empty:
            continue
        mx = float(sub["apss_mean"].mean())
        my = float(sub["escv_mean"].mean())
        st = STYLES[m]
        ax.scatter(
            mx, my, s=135 if m.endswith("0.5)") else 88,
            color=st["color"], marker=st["marker"], edgecolor="#111111", linewidth=0.95,
            zorder=4, label=st["short"],
        )
        dx, dy = label_offsets.get(m, (10, 8))
        ax.annotate(
            f"{st['short']}\n({mx:.2f}, {my:.3f})", (mx, my),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if "MEA" in m else "normal",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
        )
    # Outlier callout for APS
    aps_sub = combined[combined["method"] == "APS"]
    aps_x = float(aps_sub["apss_mean"].mean())
    aps_y = float(aps_sub["escv_mean"].mean())
    ax.annotate(
        f"APS 离群基准 →\n(APSS={aps_x:.2f}, ESCV={aps_y:.3f})",
        xy=(3.24, 0.163), xytext=(2.89, 0.161),
        fontsize=7.4, color="#6E2C00", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF0E6", "edgecolor": "#D55E00", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.1},
    )
    ax.set_xlabel("四模型平均 APSS ↓（竞争核心区放大）")
    ax.set_ylabel("四模型平均 ESCV (j ≥ 1) ↓（越低越均衡）")
    ax.set_xlim(2.55, 3.25)
    ax.set_ylim(0.152, 0.275)
    ax.set_title("(c) CIFAR-100 APSS–ESCV 帕累托权衡前沿")

    fig.suptitle(
        "MEA-SAPS 组件消融与效率—条件覆盖帕累托权衡分析（CIFAR-100, α = 0.10）",
        fontsize=12.6, fontweight="bold", y=1.05
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10, rect=(0, 0, 1, 0.94))
    save_both(fig, fig_dir / "fig4_mea_saps_ablation_pareto")


def plot_fig5_stress(temp_df: pd.DataFrame, corr_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)
    temp_order = ["0.3", "0.5", "1.0", "1.5", "2.5", "T_TS"]
    temp_x = np.arange(len(temp_order))
    methods = ["LAC", "APS", "RAPS", "SAPS", "MEA-SAPS(eta=0.0)", "MEA-SAPS(eta=0.5)"]

    v_temp = temp_df[temp_df["model_key"] == "vgg16_bn"]
    # Panel (a): APSS vs Temperature (VGG-16-BN)
    ax = axes[0, 0]
    for m in methods:
        sub = v_temp[v_temp["method"] == m].set_index("temp_label").loc[temp_order]
        st = STYLES[m]
        ax.plot(
            temp_x, sub["apss_mean"].to_numpy(),
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=1.8, markersize=6.0, label=st["short"],
        )
    ax.set_xticks(temp_x)
    ax.set_xticklabels(["0.3", "0.5", "1.0\n(原始)", "1.5", "2.5", "T_TS\n(拟合)"])
    ax.set_xlabel("温度缩放系数 T（小=极端过自信，大=欠自信）")
    ax.set_ylabel("平均预测集规模 APSS ↓")
    ax.set_title("(a) 失校准温度谱：VGG-16-BN APSS 响应")
    ax.legend(loc="upper left", ncol=2, fontsize=7.8)

    # Panel (b): ESCV vs Temperature (VGG-16-BN)
    ax = axes[0, 1]
    for m in methods:
        sub = v_temp[v_temp["method"] == m].set_index("temp_label").loc[temp_order]
        st = STYLES[m]
        ax.plot(
            temp_x, sub["escv_mean"].to_numpy(),
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=1.8, markersize=6.0, label=st["short"],
        )
    ax.set_xticks(temp_x)
    ax.set_xticklabels(["0.3", "0.5", "1.0\n(原始)", "1.5", "2.5", "T_TS\n(拟合)"])
    ax.set_xlabel("温度缩放系数 T")
    ax.set_ylabel("逐规模覆盖违背度 ESCV (j ≥ 1) ↓")
    ax.set_title("(b) 失校准温度谱：VGG-16-BN ESCV 响应")
    ax.legend(loc="upper left", ncol=2, fontsize=7.8)

    # Panel (c): Coverage decay under Gaussian noise shift (clean_cal vs mixed_cal, ResNet-56)
    ax = axes[1, 0]
    sevs = [0, 1, 2, 3]
    for regime, r_lbl, ls_mod in [
        ("clean_cal_to_shifted_test", "纯干净校准", "--"),
        ("mixed_cal_to_shifted_test", "混合域校准", "-"),
    ]:
        for m in ["SAPS", "MEA-SAPS(eta=0.5)", "APS"]:
            vals = []
            for s in sevs:
                if s == 0:
                    row = corr_df[(corr_df["model_key"] == "resnet56") & (corr_df["corruption"] == "clean") & (corr_df["method"] == m)]
                else:
                    row = corr_df[(corr_df["model_key"] == "resnet56") & (corr_df["corruption"] == "gaussian_noise") & (corr_df["severity"] == s) & (corr_df["regime"] == regime) & (corr_df["method"] == m)]
                vals.append(float(row["coverage_mean"].iloc[0]))
            st = STYLES[m]
            ax.plot(
                sevs, vals, color=st["color"], marker=st["marker"], linestyle=ls_mod,
                linewidth=1.85, markersize=6.0, label=f"{st['short']} ({r_lbl})",
            )
    ax.axhline(0.90, color="#333333", ls=":", lw=1.2, label="目标 1−α = 0.90")
    ax.set_xticks(sevs)
    ax.set_xticklabels(["Clean (s=0)", "s=1", "s=2", "s=3"])
    ax.set_xlabel("高斯噪声失真严重度 (Gaussian Noise)")
    ax.set_ylabel("实测边际覆盖率 (Coverage)")
    ax.set_title("(c) 分布偏移覆盖率衰减与混合校准恢复 (ResNet-56)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.4)

    # Panel (d): Mean APSS across 3 corruptions under mixed_cal (ResNet-56)
    ax = axes[1, 1]
    corrs = ["gaussian_noise", "gaussian_blur", "contrast_shift"]
    corr_names = ["高斯噪声", "高斯模糊", "对比度偏移"]
    xc = np.arange(len(corrs))
    w = 0.19
    show_m = ["LAC", "APS", "SAPS", "MEA-SAPS(eta=0.5)"]
    offs = np.linspace(-1.5 * w, 1.5 * w, len(show_m))
    for i, m in enumerate(show_m):
        heights = [
            float(
                corr_df[
                    (corr_df["model_key"] == "resnet56")
                    & (corr_df["corruption"] == cn)
                    & (corr_df["severity"] == 3)
                    & (corr_df["regime"] == "mixed_cal_to_shifted_test")
                    & (corr_df["method"] == m)
                ]["apss_mean"].iloc[0]
            )
            for cn in corrs
        ]
        st = STYLES[m]
        bars = ax.bar(
            xc + offs[i], heights, w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.8,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.2,
            )
    ax.set_xticks(xc)
    ax.set_xticklabels(corr_names)
    ax.set_ylabel("重度失真 (s=3) APSS ↓")
    ax.set_title("(d) 三类图像失真下预测集规模对比 (混合校准, ResNet-56)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    fig.suptitle(
        "概率失校准温度谱与真实 GPU 图像失真分布偏移压力测试（CIFAR-100, α = 0.10）",
        fontsize=12.6, fontweight="bold", y=0.99
    )
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.10, rect=(0, 0, 1, 0.955))
    save_both(fig, fig_dir / "fig5_stress_temp_and_corruption")


def main() -> None:
    configure_style()
    tdir = PROJECT_ROOT / "results" / "tables"
    fdir = PROJECT_ROOT / "results" / "figures"

    diag_df = pd.read_csv(tdir / "saps_bottleneck_diagnosis.csv")
    main_df = pd.read_csv(tdir / "mea_saps_main_comparison.csv")
    abl_df = pd.read_csv(tdir / "mea_saps_ablation.csv")
    temp_df = pd.read_csv(tdir / "stress_temperature_sweep.csv")
    corr_df = pd.read_csv(tdir / "stress_corruption_shift.csv")

    plot_fig3_diagnosis(diag_df, fdir)
    plot_fig4_ablation_pareto(main_df, abl_df, fdir)
    plot_fig5_stress(temp_df, corr_df, fdir)
    print(f"Generated Round 02 figures under {fdir}:")
    for p in sorted(fdir.glob("fig[345]*")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
