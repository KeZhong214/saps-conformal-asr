"""Publication-grade dual-encoded Fig 6 for Round 05 Speech/ASR Large-Vocabulary Extension."""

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
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CCCCCC",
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
    "MEA-SAPS(eta=0.5)": {"color": "#CC79A7", "marker": "P", "ls": "-", "hatch": "oo", "ec": "#63284A", "short": "MEA(0.5)"},
    "RC-SAPS": {"color": "#E69F00", "marker": "v", "ls": "--", "hatch": "++", "ec": "#7A5200", "short": "RC-SAPS"},
    "RC-MEA-SAPS": {"color": "#8C564B", "marker": "<", "ls": "-.", "hatch": "--", "ec": "#4A2C26", "short": "RC-MEA"},
    "ConfTS-SAPS": {"color": "#17BECF", "marker": ">", "ls": ":", "hatch": "//", "ec": "#0A5962", "short": "ConfTS"},
    "ConfTS-RC-MEA-SAPS": {"color": "#000000", "marker": "*", "ls": "-", "hatch": "**", "ec": "#000000", "short": "Fusion"},
}


def plot_fig6_speech(sum_df: pd.DataFrame, shift_df: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.4), constrained_layout=True)

    # Panel (a): Log-scale dynamic candidate tree width (APSS out of K=51,864) @ alpha=0.10
    ax = axes[0]
    settings = ["whisper_tiny_clean", "whisper_base_clean", "whisper_base_snr10", "whisper_base_snr5"]
    s_labels = ["Tiny\n(Clean)", "Base\n(Clean)", "Base\n(SNR 10dB)", "Base\n(SNR 5dB)"]
    show_m = ["LAC", "APS", "RAPS", "SAPS", "RC-MEA-SAPS", "ConfTS-RC-MEA-SAPS"]
    s10 = sum_df[np.isclose(sum_df["alpha"], 0.10)]
    x = np.arange(len(settings))
    w = 0.132
    offs = np.linspace(-2.5 * w, 2.5 * w, len(show_m))
    max_val = 1.0
    for i, m in enumerate(show_m):
        sub = s10[s10["method"] == m].set_index("setting_key").loc[settings]
        vals = np.maximum(0.5, sub["apss_mean"].to_numpy())
        max_val = max(max_val, float(vals.max()))
        st = STYLES[m]
        bars = ax.bar(
            x + offs[i], vals, w,
            label=st["short"], color=st["color"], edgecolor=st["ec"],
            hatch=st["hatch"], linewidth=0.7,
        )
        if m in ("APS", "ConfTS-RC-MEA-SAPS"):
            for bar, pval in zip(bars, sub["vocab_pruning_pct_mean"].to_numpy()):
                h = bar.get_height()
                txt = f"{h:.0f}" if h >= 100 else f"{h:.1f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2, h * 1.15, txt,
                    ha="center", va="bottom", fontsize=6.1, rotation=90 if h >= 50 else 0,
                )
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels)
    ax.set_ylabel("候选词树宽度 APSS（对数刻度，K = 51,864）↓")
    ax.set_ylim(0.8, max_val * 5.5)
    ax.set_title("(a) 词表动态剪枝宽度 APSS (α = 0.10)")
    ax.legend(loc="upper left", ncol=3, fontsize=7.1)
    # Add crisp pruning callout note in open space above Base/Clean bars
    f_clean = float(s10[(s10["setting_key"] == "whisper_base_clean") & (s10["method"] == "ConfTS-RC-MEA-SAPS")]["vocab_pruning_pct_mean"].iloc[0])
    ax.text(
        0.50, 0.78, f"Fusion 干净语音剪枝率\n{f_clean:.3f}% (K=51,864)",
        transform=ax.transAxes, ha="center", va="center", fontsize=6.8,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F4F6F9", "edgecolor": "#0072B2", "lw": 0.8},
    )

    # Panel (b): APSS vs ESCV trade-off on Whisper-Base (Clean, 10dB, 5dB) @ alpha=0.10 & 0.05
    ax = axes[1]
    base_keys = ["whisper_base_clean", "whisper_base_snr10", "whisper_base_snr5"]
    b_sub = sum_df[sum_df["setting_key"].isin(base_keys)]
    lbl_offsets = {
        "RAPS": (10, 6),
        "RC-MEA-SAPS": (14, 1),
        "SAPS": (14, -9),
        "ConfTS-SAPS": (26, -1),
        "ConfTS-RC-MEA-SAPS": (18, -16),
        "LAC": (9, -6),
        "APS": (-26, 12),
    }
    for alpha, mk_fill, lbl_a in [(0.10, True, "α=0.10"), (0.05, False, "α=0.05")]:
        sa = b_sub[np.isclose(b_sub["alpha"], alpha)]
        for m in ["LAC", "APS", "RAPS", "SAPS", "RC-MEA-SAPS", "ConfTS-SAPS", "ConfTS-RC-MEA-SAPS"]:
            sm = sa[sa["method"] == m]
            mx = float(sm["apss_mean"].mean())
            my = float(sm["escv_mean"].mean())
            st = STYLES[m]
            ax.scatter(
                mx, my,
                s=115 if m == "ConfTS-RC-MEA-SAPS" else 78,
                color=st["color"] if mk_fill else "white",
                edgecolor=st["color"] if not mk_fill else "#111111",
                linewidth=1.5 if not mk_fill else 0.8,
                marker=st["marker"], zorder=4,
            )
            if alpha == 0.10:
                dx, dy = lbl_offsets.get(m, (8, 4))
                ax.annotate(
                    st["short"], (mx, my),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.6, fontweight="bold" if "Fusion" in st["short"] or "RC-MEA" in st["short"] else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "shrinkA": 1, "shrinkB": 3},
                )
    # Compact legend handles for alpha + method style
    h_a10 = ax.scatter([], [], color="#333333", marker="o", s=55, label="实心: α = 0.10")
    h_a05 = ax.scatter([], [], color="white", edgecolor="#333333", linewidth=1.4, marker="o", s=55, label="空心: α = 0.05")
    ax.set_xscale("log")
    ax.set_xlabel("Whisper-Base 三噪声均值 APSS（对数）↓")
    ax.set_ylabel("逐规模覆盖违背度 ESCV (j ≥ 1) ↓")
    ax.set_title("(b) 效率—条件覆盖权衡 (Base Clean/10/5 dB)")
    ax.legend(handles=[h_a10, h_a05], loc="upper right", fontsize=7.6)

    # Panel (c): Clean-calibrated -> Noisy-tested acoustic shift (alpha=0.10)
    ax = axes[2]
    snr_order = ["whisper_base_clean", "whisper_base_snr10", "whisper_base_snr5"]
    snr_x = np.arange(3)
    snr_lbls = ["Clean\n(源域)", "SNR 10dB\n(中噪声)", "SNR 5dB\n(重噪声)"]
    sh10 = shift_df[np.isclose(shift_df["alpha"], 0.10)]
    ax.axhline(0.90, color="#333333", ls=":", lw=1.2, label="目标 1−α = 0.90")
    for m in ["LAC", "APS", "SAPS", "RC-MEA-SAPS", "ConfTS-RC-MEA-SAPS"]:
        sub = sh10[sh10["method"] == m].set_index("test_setting").loc[snr_order]
        st = STYLES[m]
        ax.plot(
            snr_x, sub["coverage_mean"].to_numpy(),
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=1.9, markersize=6.2, label=st["short"],
        )
    ax.set_xticks(snr_x)
    ax.set_xticklabels(snr_lbls)
    ax.set_ylabel("实测 Token 边际覆盖率 (Coverage)")
    ax.set_ylim(max(0.0, float(sh10["coverage_mean"].min()) - 0.08), 0.96)
    ax.set_title("(c) 跨信噪比声学偏移覆盖衰减 (干净标定→含噪测试)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.3)

    # Annotate Fusion singleton rate & APSS drop/rise at SNR 5dB
    f5 = sh10[(sh10["test_setting"] == "whisper_base_snr5") & (sh10["method"] == "ConfTS-RC-MEA-SAPS")].iloc[0]
    ax.text(
        0.98, 0.95,
        f"SNR 5dB Fusion\nCov={f5['coverage_mean']:.3f}\nAPSS={f5['apss_mean']:.1f}\nSing={f5['singleton_rate_mean']*100:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF7E6", "edgecolor": "#E69F00", "lw": 0.8},
    )

    fig.suptitle(
        "跨模态拓展：Whisper 语音识别大词表（K = 51,864）共形候选词树剪枝与声学偏移评估（LibriSpeech dev-clean）",
        fontsize=12.4, fontweight="bold", y=1.05
    )
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.10, rect=(0, 0, 1, 0.94))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    configure_style()
    tdir = PROJECT_ROOT / "results" / "tables"
    sum_df = pd.read_csv(tdir / "speech_asr_extension_summary.csv")
    shift_df = pd.read_csv(tdir / "speech_asr_cross_snr_shift.csv")
    out_base = PROJECT_ROOT / "results" / "figures" / "fig6_speech_asr_extension"
    plot_fig6_speech(sum_df, shift_df, out_base)
    print(f"Generated {out_base.with_suffix('.png').name} & .pdf")


if __name__ == "__main__":
    main()
