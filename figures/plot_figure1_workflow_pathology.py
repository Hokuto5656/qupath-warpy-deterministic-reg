#!/usr/bin/env python3
"""Generate Figure 1 (v04): Workflow, QuPath Pathology, and 4x Visual QC Examples.

Reads real institutional QuPath exports and 4x visual QC overlays (read-only):
  - JSNO44_Presentation/images/marged/fig1_he.png
  - JSNO44_Presentation/images/marged/fig3_merged.png
  - Results/qc_overlays/P033_Proposed_4x_overlay.png
  - Results/qc_overlays/P002_Proposed_4x_overlay.png
Outputs to Figures/:
  - Figures/Figure1_v04_workflow_pathology.png (600 dpi, RGB 8-bit)
  - Figures/Figure1_v04_workflow_pathology.pdf (vector)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = REPO_ROOT.parent
HE_IMG = SHARED_ROOT / "JSNO44_Presentation" / "images" / "marged" / "fig1_he.png"
MERGED_IMG = (
    SHARED_ROOT / "JSNO44_Presentation" / "images" / "marged" / "fig3_merged.png"
)
QC_PASS_IMG = REPO_ROOT / "Results" / "qc_overlays" / "P033_Proposed_4x_overlay.png"
QC_FAIL_IMG = REPO_ROOT / "Results" / "qc_overlays" / "P002_Proposed_4x_overlay.png"
OUT_PNG = REPO_ROOT / "Figures" / "Figure1_v04_workflow_pathology.png"
OUT_PDF = REPO_ROOT / "Figures" / "Figure1_v04_workflow_pathology.pdf"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _draw_stage_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    title: str,
    subtitle: str,
    body: str,
) -> None:
    """Draw a rounded workflow stage card with title, subtitle, and body."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        transform=ax.transAxes,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h - 0.095,
        title,
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=edgecolor,
        transform=ax.transAxes,
    )
    ax.text(
        x + w / 2,
        y + h - 0.22,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        style="italic",
        color="#333333",
        transform=ax.transAxes,
    )
    ax.text(
        x + w / 2,
        y + h * 0.34,
        body,
        ha="center",
        va="center",
        fontsize=8.6,
        linespacing=1.42,
        color="#1f2328",
        transform=ax.transAxes,
    )


def draw_workflow_panel(ax: plt.Axes) -> None:
    """Draw Panel A: offline LLM design vs. deterministic runtime workflow."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "A. Offline LLM-Guided Design vs. Deterministic Runtime & 4× Visual QC",
        fontsize=11.4,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    ax.text(
        0.16,
        0.90,
        "OFFLINE DEVELOPMENT ONLY",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#1f4d7a",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#dce9f7",
            "edgecolor": "#7ea6d1",
            "linewidth": 0.9,
        },
        transform=ax.transAxes,
    )
    ax.text(
        0.67,
        0.90,
        "100% DETERMINISTIC CLINICAL EXECUTION  (ZERO LLM CALLS)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#155d2b",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#dff2e4",
            "edgecolor": "#78b88a",
            "linewidth": 0.9,
        },
        transform=ax.transAxes,
    )
    ax.plot(
        [0.333, 0.333],
        [0.08, 0.94],
        color="#8c959f",
        linestyle="--",
        linewidth=1.2,
        transform=ax.transAxes,
    )

    _draw_stage_box(
        ax,
        0.02,
        0.10,
        0.28,
        0.68,
        facecolor="#eef4fb",
        edgecolor="#2b5c8f",
        title="1. Offline Design",
        subtitle="Clinician + LLM (Gemini)",
        body=(
            "• Literature synthesis\n"
            "• Python module prototyping\n"
            "• Freeze best rules on dev set\n"
            "• Zero LLM calls at runtime"
        ),
    )
    _draw_stage_box(
        ax,
        0.365,
        0.10,
        0.285,
        0.68,
        facecolor="#edf7ef",
        edgecolor="#1b7837",
        title="2. Proposed Pipeline",
        subtitle="QuPath / Warpy (~28 s/slide)",
        body=(
            "• Stain-aware gradient match\n"
            "• Lumen + tissue anchors\n"
            "• Distortion / folding guard\n"
            "• 100% reproducible, 0% folding"
        ),
    )
    _draw_stage_box(
        ax,
        0.70,
        0.10,
        0.28,
        0.68,
        facecolor="#fdf6e7",
        edgecolor="#b86b00",
        title="3. 4× Visual QC & Analysis",
        subtitle="Human check (~10–20 s/slide)",
        body=(
            "• Marker-blinded 4× overlay\n"
            "• Flags ≥50 µm (~28 px) shifts\n"
            "• Exclude torn or shifted tissue\n"
            "• Safe single-cell mapping"
        ),
    )

    arrow_kw = {
        "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
        "color": "#444444",
        "linewidth": 2.0,
        "mutation_scale": 14,
    }
    ax.add_patch(
        FancyArrowPatch(
            (0.312, 0.44), (0.354, 0.44), transform=ax.transAxes, **arrow_kw
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.662, 0.44), (0.689, 0.44), transform=ax.transAxes, **arrow_kw
        )
    )


def _load_on_white(img_path: Path) -> Image.Image:
    """Composite RGBA/RGB image onto white to avoid black transparency."""
    with Image.open(img_path) as im:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        merged = Image.alpha_composite(bg, rgba).convert("RGB")
        merged.thumbnail((1800, 1200), Image.Resampling.LANCZOS)
        return merged


def _load_cropped_rgb(
    img_path: Path, box_frac: tuple[float, float, float, float]
) -> Image.Image:
    """Load an RGB image cropped by fractional (left, top, right, bottom)."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        left, top, right, bottom = box_frac
        cropped = rgb.crop(
            (int(w * left), int(h * top), int(w * right), int(h * bottom))
        )
        cropped.thumbnail((1800, 1200), Image.Resampling.LANCZOS)
        return cropped


def _style_image_axes(ax: plt.Axes, title: str, footer: str) -> None:
    """Hide ticks and add a clean thin frame, title, and footer label."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#b8bec4")
        spine.set_linewidth(1.0)
    ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", pad=7)
    ax.set_xlabel(footer, fontsize=8.3, color="#444444", labelpad=6)


def draw_qc_panel(
    ax: plt.Axes,
    img_path: Path,
    crop_frac: tuple[float, float, float, float],
    title: str,
    footer: str,
    badge_text: str,
    badge_bg: str,
    badge_fg: str,
) -> None:
    """Display a real cropped two-color 4x visual QC overlay with status badge."""
    ax.imshow(_load_cropped_rgb(img_path, crop_frac), aspect="equal")
    _style_image_axes(ax, title, footer)
    ax.text(
        0.025,
        0.93,
        badge_text,
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=badge_fg,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": badge_bg,
            "edgecolor": badge_fg,
            "linewidth": 1.1,
            "alpha": 0.94,
        },
        transform=ax.transAxes,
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
    """Build Figure 1 (v04): workflow, QuPath pathology, and 4x visual QC."""
    fig = plt.figure(figsize=(13.0, 10.6), dpi=600, facecolor="white")
    gs = fig.add_gridspec(
        3, 2, height_ratios=[0.84, 1.18, 1.04], hspace=0.22, wspace=0.07
    )

    ax_top = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])

    draw_workflow_panel(ax_top)

    ax_b.imshow(_load_on_white(HE_IMG), aspect="equal")
    _style_image_axes(
        ax_b,
        "B. Reference H&E Tissue Compartments (QuPath)",
        "Whole-slide H&E classifier & inset: tumor, stroma, necrosis, and vessel regions",
    )

    ax_c.imshow(_load_on_white(MERGED_IMG), aspect="equal")
    _style_image_axes(
        ax_c,
        "C. Serial Brightfield IHC Mapped onto H&E Single-Cell Space",
        "Stacked 4-µm serial IHC slides warped into the H&E frame with cell detections",
    )

    draw_qc_panel(
        ax_d,
        QC_PASS_IMG,
        crop_frac=(0.0, 0.0, 1.0, 1.0),
        title="D. 4× Visual QC: Pass (P033, median 15.5 µm)",
        footer="1.774 µm/px two-color 4× overlay: aligned H&E (red) and IHC (cyan) vessels and edges",
        badge_text="PASS: Aligned contours",
        badge_bg="#e6f4ea",
        badge_fg="#155d2b",
    )
    draw_qc_panel(
        ax_e,
        QC_FAIL_IMG,
        crop_frac=(0.0, 0.0, 1.0, 1.0),
        title="E. 4× Visual QC: Flagged Shift (P002, median 63.1 µm)",
        footer="0% folding mathematically, yet detached fragment shift caught in under 10 s",
        badge_text="FLAGGED: Split contours",
        badge_bg="#fce8e6",
        badge_fg="#a50e0e",
    )

    fig.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.05)
    save_rgb_600dpi(fig, OUT_PNG, OUT_PDF)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
