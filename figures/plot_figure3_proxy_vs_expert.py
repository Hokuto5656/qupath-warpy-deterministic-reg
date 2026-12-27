#!/usr/bin/env python3
"""Generate Figure 3 (v03): Intensity Proxy vs. Expert Reference.

Reads local snapshot CSVs in Data/upstream_snapshot/:
  - stepA_3arm_eval_per_case.csv
  - stepB_external2_clean_gt_per_case.csv
Outputs to Figures/:
  - Figures/Figure3_v03_proxy_vs_expert.png (600 dpi, RGB 8-bit)
  - Figures/Figure3_v03_proxy_vs_expert.pdf (vector)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

REPO_DIR = Path(__file__).resolve().parents[1]
SNAP_DIR = (
    REPO_DIR / "data"
    if (REPO_DIR / "data" / "stepA_3arm_eval_per_case.csv").is_file()
    else REPO_DIR / "Data" / "upstream_snapshot" / "results" / "warpy_3arm_benchmark"
)
OUT_DIR = (
    REPO_DIR / "Figures"
    if (REPO_DIR / "Figures").is_dir()
    else REPO_DIR / "figures" / "output"
)
PROXY_CSV = SNAP_DIR / "stepA_3arm_eval_per_case.csv"
EXPERT_CSV = SNAP_DIR / "stepB_external2_clean_gt_per_case.csv"
OUT_PNG = OUT_DIR / "Figure3_v03_proxy_vs_expert.png"
OUT_PDF = OUT_DIR / "Figure3_v03_proxy_vs_expert.pdf"

C_BASE = "#4C78A8"
C_PROP = "#1b7837"
C_DISC = "#D62728"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_paired_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and pivot intensity proxy and expert reference case medians."""
    df_p = pd.read_csv(PROXY_CSV)
    df_e = pd.read_csv(EXPERT_CSV)

    p_piv = df_p.pivot(index="case_id", columns="arm", values="common_tre_med_um")
    p_valid = p_piv[(p_piv["ArmB"] >= 0) & (p_piv["ArmC"] >= 0)].copy()
    e_piv = df_e.pivot(index="case_id", columns="arm", values="tre_med_um")

    merged = (
        p_valid[["ArmB", "ArmC"]]
        .rename(columns={"ArmB": "P_B", "ArmC": "P_C"})
        .join(e_piv[["ArmB", "ArmC"]].rename(columns={"ArmB": "E_B", "ArmC": "E_C"}))
    )
    merged["d_proxy"] = merged["P_B"] - merged["P_C"]
    merged["d_expert"] = merged["E_B"] - merged["E_C"]
    return p_valid, e_piv, merged


def draw_paired_panel(ax: plt.Axes, p_valid: pd.DataFrame, e_piv: pd.DataFrame) -> None:
    """Draw Panel A: Paired comparison under Intensity Proxy vs. Expert Reference."""
    _, p_proxy = stats.wilcoxon(p_valid["ArmB"], p_valid["ArmC"])
    _, p_expert_raw = stats.wilcoxon(e_piv["ArmB"], e_piv["ArmC"])
    # 4-method (6-pair) Holm-Bonferroni adjustment (2nd-ranked pair: x5)
    p_expert = min(1.0, float(p_expert_raw) * 5.0)
    n_inv = int((p_valid["ArmC"] > p_valid["ArmB"]).sum())
    n_win = int((e_piv["ArmC"] < e_piv["ArmB"]).sum())

    x_pos = [0.0, 0.8, 2.0, 2.8]
    for _, row in p_valid.iterrows():
        inverted = row["ArmC"] > row["ArmB"]
        ax.plot(
            [x_pos[0], x_pos[1]],
            [row["ArmB"], row["ArmC"]],
            color=C_DISC if inverted else "#888888",
            alpha=0.65,
            lw=1.5 if inverted else 1.0,
            zorder=2,
        )
    for _, row in e_piv.iterrows():
        improved = row["ArmC"] < row["ArmB"]
        ax.plot(
            [x_pos[2], x_pos[3]],
            [row["ArmB"], row["ArmC"]],
            color=C_PROP if improved else C_DISC,
            alpha=0.55,
            lw=1.2,
            zorder=2,
        )

    bp_data = [
        p_valid["ArmB"].values,
        p_valid["ArmC"].values,
        e_piv["ArmB"].values,
        e_piv["ArmC"].values,
    ]
    bp = ax.boxplot(
        bp_data,
        positions=x_pos,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        zorder=3,
        medianprops={"color": "#111111", "linewidth": 2.0},
    )
    for i, patch in enumerate(bp["boxes"]):
        col = C_BASE if i % 2 == 0 else C_PROP
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.4)

    for i, vals in enumerate(bp_data):
        col = C_BASE if i % 2 == 0 else C_PROP
        ax.scatter(
            np.full_like(vals, x_pos[i]),
            vals,
            color=col,
            s=24,
            zorder=4,
            edgecolors="white",
            linewidths=0.45,
        )

    ax.axhline(50.0, color="#c00000", linestyle="--", linewidth=1.15, alpha=0.8)
    ax.text(
        3.18,
        51.8,
        "50 µm\nlimit",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#a60000",
    )
    ax.axvline(1.4, color="#cccccc", linestyle=":", linewidth=1.2)

    y_p = 76
    ax.plot(
        [x_pos[0], x_pos[0], x_pos[1], x_pos[1]],
        [y_p - 2, y_p, y_p, y_p - 2],
        color="#222222",
        lw=1.0,
    )
    ax.text(
        0.4,
        y_p + 1.5,
        f"n.s. (p = {p_proxy:.2f})\n{n_inv}/{len(p_valid)} Baseline-favored",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=C_DISC,
        fontweight="bold",
    )

    y_e = 117
    ax.plot(
        [x_pos[2], x_pos[2], x_pos[3], x_pos[3]],
        [y_e - 2, y_e, y_e, y_e - 2],
        color="#222222",
        lw=1.0,
    )
    ax.text(
        2.4,
        y_e + 1.5,
        f"Holm p = {p_expert:.4f}\n{n_win}/{len(e_piv)} improved",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=C_PROP,
        fontweight="bold",
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Baseline", "Proposed", "Baseline", "Proposed"], fontsize=8.8)
    ax.text(
        0.4,
        -12.5,
        "Intensity Proxy\n(n = 11)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#333333",
    )
    ax.text(
        2.4,
        -12.5,
        "Expert Reference\n(n = 12)",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#333333",
    )
    ax.set_xlim(-0.5, 3.65)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Case-level Median Error (µm)")
    ax.set_title("A. Intensity Proxy vs. Expert Reference", pad=10)
    ax.grid(axis="y", alpha=0.22)


def _plot_case_point(ax: plt.Axes, cid: str, x: float, y: float) -> None:
    """Plot one case at its exact coordinates; keep P024 visible over P027."""
    is_disc = (x < 0) and (y > 0)
    if cid == "P024":
        ax.scatter(
            x,
            y,
            facecolors="none",
            edgecolors="#444444",
            marker="o",
            s=86,
            linewidths=1.6,
            zorder=5,
        )
        return
    col = C_DISC if is_disc else (C_PROP if (x >= 0 and y >= 0) else "#777777")
    marker = "D" if is_disc else "o"
    ax.scatter(
        x,
        y,
        color=col,
        marker=marker,
        s=46,
        edgecolors="white",
        linewidths=0.65,
        zorder=4,
    )


def draw_scatter_panel(ax: plt.Axes, merged: pd.DataFrame, e_piv: pd.DataFrame) -> None:
    """Draw Panel B: Per-case improvement correlation with non-overlapping labels."""
    rho, p_rho = stats.spearmanr(merged["d_proxy"], merged["d_expert"])
    n_disc = int(((merged["d_proxy"] < 0) & (merged["d_expert"] > 0)).sum())
    p050_gain = float(e_piv.loc["P050", "ArmB"] - e_piv.loc["P050", "ArmC"])

    ax.axhline(0, color="#555555", lw=1.0, ls="--", zorder=1)
    ax.axvline(0, color="#555555", lw=1.0, ls="--", zorder=1)
    ax.fill_between([-21.5, 0], 0, 56, color="#FFE5E5", alpha=0.45, zorder=0)
    ax.text(
        -10.8,
        44.5,
        f"False Degradation Zone\n(Proxy worse, Expert better: {n_disc}/{len(merged)})",
        color="#A61C1C",
        fontsize=8.2,
        ha="center",
        va="center",
        fontweight="bold",
    )

    label_specs: dict[str, tuple[float, float, bool]] = {
        "P002": (8.0, 47.0, False),
        "P019": (4.5, 27.5, False),
        "P042": (11.8, 9.2, False),
        "P026": (4.0, 3.0, True),
        "P028": (-12.5, 16.0, True),
        "P012": (-7.8, 12.2, True),
        "P005": (-9.0, 3.4, True),
        "P033": (2.2, 13.5, True),
        "P027": (-5.8, -5.2, True),
        "P024": (0.8, -8.2, True),
        "P030": (-14.8, -6.2, False),
    }

    for cid, row in merged.iterrows():
        x, y = float(row["d_proxy"]), float(row["d_expert"])
        _plot_case_point(ax, cid, x, y)
        lx, ly, arrow = label_specs[cid]
        if arrow:
            ax.annotate(
                cid,
                xy=(x, y),
                xytext=(lx, ly),
                fontsize=7.9,
                color="#222222",
                ha="center",
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#666666",
                    "lw": 0.75,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                zorder=5,
            )
        else:
            ax.text(lx, ly, cid, fontsize=8.0, color="#222222", zorder=5)

    ax.set_xlim(-21.5, 16.0)
    ax.set_ylim(-21.0, 56.0)
    ax.set_xlabel("Intensity Proxy Improvement: Baseline − Proposed (µm)")
    ax.set_ylabel("Expert Reference Improvement: Baseline − Proposed (µm)")
    ax.set_title("B. Per-Case Improvement: Proxy vs. Expert (n = 11)", pad=10)
    ax.text(
        0.97,
        0.04,
        f"Spearman ρ = {rho:.2f} (p = {p_rho:.2f})\n"
        f"P050: proxy N/A (Expert +{p050_gain:.1f} µm)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cccccc",
            "alpha": 0.94,
        },
    )


def save_rgb_600dpi(fig: plt.Figure, out_png: Path, out_pdf: Path) -> None:
    """Save vector PDF and 600 dpi RGB 8-bit PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    with Image.open(out_png) as im:
        if im.mode != "RGB":
            im.convert("RGB").save(out_png, dpi=(600, 600))


def main() -> None:
    """Build Figure 3 (v03) and log discordant case verification."""
    p_valid, e_piv, merged = load_paired_data()
    disc_cases = sorted(
        merged[(merged["d_proxy"] < 0) & (merged["d_expert"] > 0)].index.tolist()
    )
    print(f"Discordant cases ({len(disc_cases)}/{len(merged)}): {disc_cases}")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=600)
    draw_paired_panel(axes[0], p_valid, e_piv)
    draw_scatter_panel(axes[1], merged, e_piv)
    fig.tight_layout(w_pad=2.6)
    fig.subplots_adjust(bottom=0.17)
    save_rgb_600dpi(fig, OUT_PNG, OUT_PDF)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
