#!/usr/bin/env python3
"""Generate Figure 2 (v03) and Supplementary Figure S1 (v03).

Reads local snapshot CSVs in Results/:
  - Results/rebenchmark_per_case.csv
  - Results/rebenchmark_per_point.csv
Outputs to Figures/:
  - Figures/Figure2_v03_registration_benchmark.png (600 dpi, RGB 8-bit)
  - Figures/Figure2_v03_registration_benchmark.pdf (vector)
  - Figures/FigureS1_v03_pooled_landmarks.png (600 dpi, RGB 8-bit)
  - Figures/FigureS1_v03_pooled_landmarks.pdf (vector)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = (
    REPO_ROOT / "data" if (REPO_ROOT / "data").is_dir() else REPO_ROOT / "Results"
)
OUT_DIR = (
    REPO_ROOT / "Figures"
    if (REPO_ROOT / "Figures").is_dir()
    else REPO_ROOT / "figures" / "output"
)
CASE_CSV = DATA_DIR / "rebenchmark_per_case.csv"
PT_CSV = DATA_DIR / "rebenchmark_per_point.csv"
FIG2_PNG = OUT_DIR / "Figure2_v03_registration_benchmark.png"
FIG2_PDF = OUT_DIR / "Figure2_v03_registration_benchmark.pdf"
FIGS1_PNG = OUT_DIR / "FigureS1_v03_pooled_landmarks.png"
FIGS1_PDF = OUT_DIR / "FigureS1_v03_pooled_landmarks.pdf"

LABELS = ["Manual\n(10 min)", "Rigid-Only", "Baseline", "Proposed"]
COLORS = ["#4292c6", "#bdbdbd", "#a1d99b", "#1b7837"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Compute two-sided Wilcoxon signed-rank p-value with zero-diff guard."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0 or np.all(diff == 0):
        return 1.0
    return float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)


def add_sig_bracket(
    ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str
) -> None:
    """Draw a clean significance bracket between x1 and x2."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="#222222", linewidth=1.05)
    ax.text(
        (x1 + x2) * 0.5,
        y + h + 1.3,
        text,
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#111111",
    )


def style_boxplots(bp: dict, colors: list[str]) -> None:
    """Apply consistent muted fill colors and borders to matplotlib boxplots."""
    for patch, color in zip(bp["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(1.0)


def save_rgb_600dpi(fig: plt.Figure, out_png: Path, out_pdf: Path) -> None:
    """Save vector PDF and 600 dpi RGB 8-bit PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    with Image.open(out_png) as im:
        if im.mode != "RGB":
            im.convert("RGB").save(out_png, dpi=(600, 600))


def _annotate_effort_points(
    ax: plt.Axes, t_mins: np.ndarray, med_curve: list[float]
) -> None:
    """Label median error values above the manual effort-accuracy curve."""
    for idx, (x_val, y_val) in enumerate(zip(t_mins, med_curve, strict=True)):
        extra = (
            {
                "bbox": {
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 0.8,
                    "alpha": 0.85,
                }
            }
            if idx == 2
            else {}
        )
        ax.text(
            float(x_val),
            y_val + 4.3,
            f"{y_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#08519c",
            **extra,
        )


def draw_effort_panel(ax: plt.Axes, c7: pd.DataFrame) -> None:
    """Draw Panel A: Manual BigWarp effort-accuracy curve (n = 7 subset)."""
    p_15_vs_10 = safe_wilcoxon(c7["FairA_15m_med"], c7["FairA_10m_med"])
    p_prop_vs_15 = safe_wilcoxon(c7["ArmC_med"], c7["FairA_15m_med"])

    t_mins = np.array([5.0, 10.0, 15.0])
    for _, row in c7.iterrows():
        ax.plot(
            t_mins,
            [row["FairA_5m_med"], row["FairA_10m_med"], row["FairA_15m_med"]],
            marker="o",
            color="#4292c6",
            alpha=0.28,
            linewidth=1.1,
            markersize=3.8,
        )

    cols = ["FairA_5m_med", "FairA_10m_med", "FairA_15m_med"]
    med_curve = [float(c7[c].median()) for c in cols]
    q25_curve = [float(np.percentile(c7[c], 25)) for c in cols]
    q75_curve = [float(np.percentile(c7[c], 75)) for c in cols]

    ax.fill_between(t_mins, q25_curve, q75_curve, color="#6baed6", alpha=0.22)
    ax.plot(
        t_mins,
        med_curve,
        marker="o",
        color="#08519c",
        linewidth=2.5,
        markersize=7.0,
        zorder=4,
    )
    _annotate_effort_points(ax, t_mins, med_curve)

    rig_med7 = float(c7["Rigid_med"].median())
    prop_med7 = float(c7["ArmC_med"].median())
    white_bg = {
        "facecolor": "white",
        "edgecolor": "none",
        "pad": 1.2,
        "alpha": 0.92,
    }

    ax.axhline(50.0, color="#c00000", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.axhline(rig_med7, color="#666666", linestyle="-.", linewidth=1.35)
    ax.axhline(prop_med7, color="#1b7837", linestyle="-", linewidth=2.0)
    ax.scatter(
        [0.5],
        [prop_med7],
        marker="*",
        s=170,
        color="#1b7837",
        edgecolors="#111111",
        linewidths=0.6,
        zorder=6,
    )

    ax.text(
        15.8,
        51.6,
        "50 µm macro/paracrine limit",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="#a60000",
    )
    ax.text(
        15.8,
        rig_med7,
        f"Rigid-Only\n({rig_med7:.1f} µm)",
        ha="left",
        va="center",
        fontsize=7.7,
        color="#444444",
        bbox=white_bg,
    )
    ax.text(
        15.8,
        prop_med7,
        f"Proposed\n~0.5 min ({prop_med7:.1f} µm)",
        ha="left",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#1b7837",
        bbox=white_bg,
    )
    ax.text(
        10.0,
        88.0,
        "Manual (BigWarp)\nmedian & IQR (N = 7)",
        ha="left",
        va="top",
        fontsize=7.7,
        color="#08519c",
    )

    stats_text = (
        f"10 → 15 min: p = {p_15_vs_10:.2f} (n.s.)\n"
        f"Proposed vs. 15 min: p = {p_prop_vs_15:.3f} (7/7)"
    )
    ax.text(
        0.03,
        0.97,
        stats_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f8f9fa",
            "edgecolor": "#cccccc",
            "alpha": 0.96,
        },
        zorder=7,
    )

    ax.set_xlim(-0.5, 24.0)
    ax.set_ylim(0, 108)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["0", "5", "10", "15"], fontsize=9.2)
    ax.set_xlabel("Registration Time (min)", fontsize=10.2)
    ax.set_ylabel("Case-level Median Error (µm)", fontsize=10.2)
    ax.set_title(
        "A. Manual Effort–Accuracy Limit (N = 7)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", alpha=0.22)


def holm_adjust_pairs(
    case_df: pd.DataFrame, cols: list[str]
) -> dict[tuple[str, str], float]:
    """Compute two-sided Holm-adjusted Wilcoxon p-values across all column pairs."""
    pairs = [
        (cols[i], cols[j], safe_wilcoxon(case_df[cols[i]], case_df[cols[j]]))
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
    ]
    pairs.sort(key=lambda item: item[2])
    m = len(pairs)
    adjusted: dict[tuple[str, str], float] = {}
    running_max = 0.0
    for idx, (c1, c2, p_val) in enumerate(pairs):
        running_max = min(1.0, max(running_max, p_val * (m - idx)))
        adjusted[(c1, c2)] = running_max
        adjusted[(c2, c1)] = running_max
    return adjusted


def draw_case_panel(ax: plt.Axes, case_df: pd.DataFrame) -> None:
    """Draw Panel B: Primary case-level benchmark across N = 12 held-out cases."""
    cols = ["FairA_10m_med", "Rigid_med", "ArmB_med", "ArmC_med"]
    holm_p = holm_adjust_pairs(case_df, cols)
    p_prop_vs_man10 = holm_p[("ArmC_med", "FairA_10m_med")]
    p_prop_vs_base = holm_p[("ArmC_med", "ArmB_med")]
    data = [case_df[c].to_numpy(dtype=float) for c in cols]

    bp = ax.boxplot(
        data,
        patch_artist=True,
        showfliers=False,
        widths=0.50,
        medianprops={"color": "#111111", "linewidth": 2.0},
        whiskerprops={"color": "#444444", "linewidth": 1.1},
        capprops={"color": "#444444", "linewidth": 1.1},
    )
    style_boxplots(bp, COLORS)

    rng = np.random.default_rng(20261215)
    for idx, vals in enumerate(data, 1):
        xj = idx + rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            xj,
            vals,
            color="#1a1a1a",
            s=22,
            alpha=0.72,
            zorder=3,
            edgecolors="white",
            linewidths=0.4,
        )
        med_v = float(np.median(vals))
        ax.text(
            idx,
            -5.5,
            f"{med_v:.1f} µm",
            ha="center",
            va="top",
            fontsize=8.2,
            color="#222222",
            fontweight="bold" if idx == 4 else "normal",
        )

    ax.axhline(30.0, color="#0072B2", linestyle=":", linewidth=1.25, alpha=0.9)
    ax.axhline(50.0, color="#c00000", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(
        4.48,
        51.5,
        "50 µm limit",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="#a60000",
    )
    ax.text(
        4.48,
        30.0,
        "30 µm\ncontact",
        ha="left",
        va="center",
        fontsize=7.4,
        color="#005a8d",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "pad": 1.0,
            "alpha": 0.92,
        },
    )

    y_max_all = max(float(np.max(v)) for v in data)
    add_sig_bracket(ax, 3, 4, y_max_all + 3.0, 3.0, f"Holm p = {p_prop_vs_base:.4f}")
    add_sig_bracket(
        ax, 1, 4, y_max_all + 16.0, 3.5, f"Holm p = {p_prop_vs_man10:.4f} (12/12)"
    )

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(LABELS, fontsize=9.2)
    ax.set_xlim(0.45, 5.15)
    ax.set_ylabel("Case-level Median Error (µm)", fontsize=10.2)
    ax.set_title(
        "B. Primary Case-Level Benchmark (N = 12 Cases)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylim(-14, y_max_all + 33)
    ax.grid(axis="y", alpha=0.22)


def draw_pooled_supplementary(ax: plt.Axes, pt_df: pd.DataFrame) -> None:
    """Draw Supplementary Figure S1: Exploratory pooled landmark errors (N = 162)."""
    cols = ["tre_FairA_10min_um", "tre_Rigid_um", "tre_ArmB_um", "tre_ArmC_um"]
    holm_p = holm_adjust_pairs(pt_df, cols)
    p_prop_vs_man10 = holm_p[("tre_ArmC_um", "tre_FairA_10min_um")]
    p_prop_vs_base = holm_p[("tre_ArmC_um", "tre_ArmB_um")]

    data = [pt_df[c].to_numpy(dtype=float) for c in cols]

    bp = ax.boxplot(
        data,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        widths=0.50,
        medianprops={"color": "#111111", "linewidth": 2.0},
        whiskerprops={"color": "#444444", "linewidth": 1.1},
        capprops={"color": "#444444", "linewidth": 1.1},
    )
    style_boxplots(bp, COLORS)

    rng = np.random.default_rng(20261215)
    for idx, vals in enumerate(data, 1):
        vals_vis = np.clip(vals, 0, 158)
        xj = idx + rng.uniform(-0.15, 0.15, size=len(vals_vis))
        ax.scatter(
            xj,
            vals_vis,
            color="#1a1a1a",
            s=9,
            alpha=0.28,
            zorder=3,
            linewidths=0,
        )
        med_v = float(np.median(vals))
        le50 = float(np.mean(vals <= 50.0) * 100.0)
        ax.text(
            idx,
            -6.0,
            f"Med: {med_v:.1f} µm\n({le50:.1f}% ≤50)",
            ha="center",
            va="top",
            fontsize=7.8,
            color="#222222",
        )

    ax.axhline(30.0, color="#0072B2", linestyle=":", linewidth=1.25, alpha=0.9)
    ax.axhline(50.0, color="#c00000", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(
        4.46,
        51.8,
        "50 µm limit",
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="#a60000",
    )
    ax.text(
        4.46,
        30.0,
        "30 µm\ncontact",
        ha="left",
        va="center",
        fontsize=7.6,
        color="#005a8d",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "pad": 1.0,
            "alpha": 0.92,
        },
    )

    add_sig_bracket(ax, 3, 4, 128.0, 3.0, f"Holm p = {p_prop_vs_base:.4f}")
    add_sig_bracket(ax, 1, 4, 141.0, 3.5, f"Holm p = {p_prop_vs_man10:.2e}")

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(LABELS, fontsize=9.2)
    ax.set_xlim(0.45, 5.15)
    ax.set_ylabel("Landmark Error vs. Expert Reference (µm)", fontsize=10.0)
    ax.set_title(
        f"Exploratory Pooled Landmarks (N = {len(pt_df)} pts across 12 Cases)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylim(-23, 165)
    ax.grid(axis="y", alpha=0.22)


def main() -> None:
    """Build Figure 2 (v03) and Supplementary Figure S1 (v03)."""
    case_df = pd.read_csv(CASE_CSV)
    pt_df = pd.read_csv(PT_CSV)
    c7 = case_df[case_df["in_prespec_7"] & case_df["has_15m"]].copy()

    fig2, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=600)
    draw_effort_panel(axes[0], c7)
    draw_case_panel(axes[1], case_df)
    fig2.tight_layout(w_pad=2.4)
    save_rgb_600dpi(fig2, FIG2_PNG, FIG2_PDF)
    plt.close(fig2)

    figs1, ax_s1 = plt.subplots(figsize=(6.8, 5.0), dpi=600)
    draw_pooled_supplementary(ax_s1, pt_df)
    figs1.tight_layout()
    save_rgb_600dpi(figs1, FIGS1_PNG, FIGS1_PDF)
    plt.close(figs1)

    print(f"Saved: {FIG2_PNG}")
    print(f"Saved: {FIGS1_PNG}")


if __name__ == "__main__":
    main()
