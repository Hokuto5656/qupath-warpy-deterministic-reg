#!/usr/bin/env python3
"""Generate Figure 4 (v03): Downstream Single-Cell Impact of Registration Error.

Uses SSOT summary metrics from:
  - Data/upstream_snapshot/results/warpy_3arm_benchmark/downstream_grounding/p033_downstream_summary.md
  - Data/upstream_snapshot/results/warpy_3arm_benchmark/downstream_grounding/p002_downstream_summary.md
Outputs to Figures/:
  - Figures/Figure4_v03_downstream_single_cell.png (600 dpi, RGB 8-bit)
  - Figures/Figure4_v03_downstream_single_cell.pdf (vector)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = (
    REPO_DIR / "Figures"
    if (REPO_DIR / "Figures").is_dir()
    else REPO_DIR / "figures" / "output"
)
OUT_PNG = OUT_DIR / "Figure4_v03_downstream_single_cell.png"
OUT_PDF = OUT_DIR / "Figure4_v03_downstream_single_cell.pdf"

METHODS = ["Manual (10 min)", "Rigid-Only", "Baseline"]
COLORS = ["#4292c6", "#969696", "#74c476"]

# SSOT values relative to Proposed (Manual 10-min updated in r24)
COMPARTMENT_DISCORD = {
    "P033": [6.36, 7.90, 2.18],
    "P002": [26.34, 30.78, 21.18],
}
COMPARTMENT_KAPPA = {
    "P033": [0.8920, 0.8657, 0.9626],
    "P002": [0.6566, 0.6001, 0.7239],
}
BOUNDARY_DISCORD = {
    "P033": [2.69, 3.12, 0.76],
    "P002": [8.57, 9.13, 7.21],
}

X_LABELS = [
    "Compliant Case (P033)\n44.4k T cells | Proposed error 15.5 µm",
    "Worst Outlier (P002)\n2.5k T cells | Proposed error 63.1 µm",
]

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


def draw_grouped_bars(
    ax: plt.Axes,
    values_by_case: dict[str, list[float]],
    ylabel: str,
    title: str,
    ylim_max: float,
    kappa_by_case: dict[str, list[float]] | None = None,
    show_legend: bool = False,
) -> None:
    """Draw a 2-group, 3-bar comparison chart with value labels."""
    cases = ["P033", "P002"]
    x = np.arange(len(cases))
    width = 0.24
    offsets = [-width, 0.0, width]

    for idx, (method, color, off) in enumerate(
        zip(METHODS, COLORS, offsets, strict=True)
    ):
        vals = [values_by_case[c][idx] for c in cases]
        bars = ax.bar(
            x + off,
            vals,
            width=width * 0.92,
            color=color,
            edgecolor="#333333",
            linewidth=0.8,
            alpha=0.88,
            label=method,
            zorder=3,
        )
        for ci, bar in enumerate(bars):
            val = float(bar.get_height())
            if kappa_by_case is not None:
                kap = kappa_by_case[cases[ci]][idx]
                txt = f"{val:.1f}%\n(κ={kap:.2f})"
            else:
                txt = f"{val:.1f}%"
            ax.text(
                bar.get_x() + bar.get_width() * 0.5,
                val + ylim_max * 0.018,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#111111",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(X_LABELS, fontsize=8.8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ylim_max)
    ax.set_title(title, pad=10)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    if show_legend:
        ax.legend(
            loc="upper left",
            fontsize=8.3,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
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
    """Build Figure 4 (v03): 2-panel downstream single-cell impact."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=600)
    draw_grouped_bars(
        axes[0],
        COMPARTMENT_DISCORD,
        ylabel="Discordance vs. Proposed Comparator (%)",
        title="A. T-Cell Compartment Discordance",
        ylim_max=39.0,
        kappa_by_case=COMPARTMENT_KAPPA,
        show_legend=True,
    )
    draw_grouped_bars(
        axes[1],
        BOUNDARY_DISCORD,
        ylabel="Boundary Discordance vs. Proposed (%)",
        title="B. Tumor-Boundary Proximity Discordance (≤ 30 µm)",
        ylim_max=12.0,
        kappa_by_case=None,
        show_legend=False,
    )
    fig.tight_layout(w_pad=2.4)
    save_rgb_600dpi(fig, OUT_PNG, OUT_PDF)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
