#!/usr/bin/env python3
"""Generate Supplementary Figure S2 (v03): ACROBAT v2 external validation.

Reads finalized official ACROBAT validation data in Results/ACROBAT_External_Val/:
  - acrobat_val_v2_qc_n100.csv
  - acrobat_val_v2_metrics.json
Outputs to Figures/:
  - Figures/FigureS2_v03_acrobat_external_val.png (600 dpi, RGB 8-bit)
  - Figures/FigureS2_v03_acrobat_external_val.pdf (vector)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
ACROBAT_DIR = (
    REPO_ROOT / "data" / "acrobat_val_v2"
    if (REPO_ROOT / "data" / "acrobat_val_v2").is_dir()
    else REPO_ROOT / "Results" / "ACROBAT_External_Val"
)
OUT_DIR = REPO_ROOT / "Figures" if (REPO_ROOT / "Figures").is_dir() else REPO_ROOT / "figures" / "output"
QC_CSV = ACROBAT_DIR / "acrobat_val_v2_qc_n100.csv"
METRICS_JSON = ACROBAT_DIR / "acrobat_val_v2_metrics.json"
FIGS2_PNG = OUT_DIR / "FigureS2_v03_acrobat_external_val.png"
FIGS2_PDF = OUT_DIR / "FigureS2_v03_acrobat_external_val.pdf"

TIER_LOW = "< 500 µm"
TIER_MID = "500 to 2,000 µm"
TIER_HIGH = ">= 2,000 µm"

TIER_ORDER = [TIER_LOW, TIER_MID, TIER_HIGH]
TIER_COLORS = {
    TIER_LOW: "#1b7837",
    TIER_MID: "#2171b5",
    TIER_HIGH: "#d6604d",
}
TIER_MARKERS = {
    TIER_LOW: "o",
    TIER_MID: "s",
    TIER_HIGH: "^",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_rgb_600dpi(fig: plt.Figure, out_png: Path, out_pdf: Path) -> None:
    """Save vector PDF and 600 dpi RGB 8-bit PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    with Image.open(out_png) as im:
        if im.mode != "RGB":
            im.convert("RGB").save(out_png, dpi=(600, 600))


def load_acrobat_data() -> tuple[pd.DataFrame, dict]:
    """Load and join ACROBAT v2 per-case QC metrics with official p90 TRE."""
    df = pd.read_csv(QC_CSV)
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    p90_values = []
    for anon_id in df["anon_id"]:
        key = f"p90-{int(anon_id)}"
        if key not in metrics:
            raise KeyError(f"Missing official metric key {key!r} in {METRICS_JSON}")
        p90_values.append(float(metrics[key]))

    df = df.copy()
    df["p90_um"] = p90_values

    if len(df) != 100:
        raise ValueError(f"Expected 100 ACROBAT cases, got {len(df)}")
    if not (df["fold_pct"] == 0.0).all():
        raise ValueError("Expected 0.00% Jacobian folding across all 100 cases")

    conditions = [
        df["p90_um"] < 500.0,
        (df["p90_um"] >= 500.0) & (df["p90_um"] < 2000.0),
        df["p90_um"] >= 2000.0,
    ]
    df["tier"] = np.select(conditions, TIER_ORDER, default=TIER_HIGH)
    return df, metrics


def plot_figure_s2(df: pd.DataFrame, metrics: dict) -> None:
    """Create single-panel scatter of official p90 TRE vs. initial rigid ECC."""
    fig, ax = plt.subplots(figsize=(7.2, 5.15))

    # Shaded top-10 leaderboard median range (rank 1: 107.5 to rank 10: 139.0 um)
    ax.axhspan(107.5, 139.0, color="#636363", alpha=0.14, zorder=0)
    ax.text(
        0.015,
        122.0,
        "Top-10 leaderboard median\n(108 to 139 µm)",
        ha="left",
        va="center",
        fontsize=7.2,
        color="#444444",
    )

    # Threshold dashed lines at 500 and 2,000 um
    for y_thr, label in [(500.0, "500 µm"), (2000.0, "2,000 µm")]:
        ax.axhline(
            y_thr, color="#666666", linestyle="--", linewidth=0.9, alpha=0.85, zorder=1
        )
        ax.text(
            0.015,
            y_thr * 1.13,
            label,
            ha="left",
            va="bottom",
            fontsize=7.3,
            color="#555555",
        )

    # Vertical dotted boundary at ECC = 0.65 (zero severe failures at or above 0.65)
    ax.axvline(0.65, color="#444444", linestyle=":", linewidth=1.15, zorder=2)
    ax.text(
        0.67,
        18000.0,
        "ECC >= 0.65:\n0/22 >= 2,000 µm\n(median 523.5 µm)",
        ha="left",
        va="top",
        fontsize=7.6,
        color="#1f2328",
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#f8fafc",
            "edgecolor": "#666666",
            "linewidth": 0.8,
            "alpha": 0.94,
        },
        zorder=5,
    )

    # Plot each tier
    for tier in TIER_ORDER:
        sub = df[df["tier"] == tier]
        med_ecc = float(sub["ecc_corr"].median())
        ax.scatter(
            sub["ecc_corr"],
            sub["p90_um"],
            s=36,
            c=TIER_COLORS[tier],
            marker=TIER_MARKERS[tier],
            alpha=0.86,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
            label=f"{tier} (n={len(sub)}, med. ECC {med_ecc:.3f})",
        )

    # Highlight and annotate key cases cited in the manuscript
    callouts = [
        (69, "Case 69\n(64.0 µm)", (0.28, 52.0), "right", "center"),
        (13, "Case 13\n(98.9 µm)", (0.72, 62.0), "center", "top"),
        (
            2,
            "Case 002\n(428.5 µm)",
            (0.97, 300.0),
            "right",
            "center",
        ),
        (
            1,
            "Case 001\n(3,466.6 µm)",
            (0.03, 5200.0),
            "left",
            "center",
        ),
    ]
    by_id = df.set_index("anon_id")
    for anon_id, text, (tx, ty), ha, va in callouts:
        row = by_id.loc[anon_id]
        x_val = float(row["ecc_corr"])
        y_val = float(row["p90_um"])
        ax.scatter(
            [x_val],
            [y_val],
            s=62,
            facecolors="none",
            edgecolors="#111111",
            linewidths=1.15,
            zorder=4,
        )
        ax.annotate(
            text,
            xy=(x_val, y_val),
            xytext=(tx, ty),
            ha=ha,
            va=va,
            fontsize=7.6,
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor="#bbbbbb",
                alpha=0.92,
                linewidth=0.6,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color="#333333",
                linewidth=0.85,
                shrinkA=2,
                shrinkB=4,
            ),
            zorder=5,
        )

    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(38.0, 46000.0)
    ax.set_yticks([50, 100, 500, 2000, 10000, 30000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y):,}"))
    ax.minorticks_off()

    ax.set_xlabel("Initial rigid alignment correlation (ECC)", fontsize=9.8, labelpad=6)
    ax.set_ylabel("Official ACROBAT 90th-percentile TRE (µm)", fontsize=9.8, labelpad=6)
    ax.tick_params(axis="both", labelsize=8.6)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6, zorder=0)

    overall_med = float(metrics["medianp90s"])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=3,
        columnspacing=0.9,
        handletextpad=0.35,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=7.4,
        title=f"N = 100 pairs | 0.00% folding | overall median {overall_med:,.1f} µm",
        title_fontsize=7.6,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    save_rgb_600dpi(fig, FIGS2_PNG, FIGS2_PDF)
    plt.close(fig)


def main() -> None:
    df, metrics = load_acrobat_data()
    plot_figure_s2(df, metrics)
    print(f"Saved: {FIGS2_PNG}")
    print(f"Saved: {FIGS2_PDF}")
    for tier in TIER_ORDER:
        sub = df[df["tier"] == tier]
        print(f"  {tier}: n={len(sub)}, median ecc_corr={sub['ecc_corr'].median():.4f}")


if __name__ == "__main__":
    main()
