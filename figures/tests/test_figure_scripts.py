"""Regression tests for the v03 manuscript figure scripts and outputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
from types import ModuleType

import numpy as np
from PIL import Image
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parent
FIGURES_DIR = REPO_ROOT / "Figures"
DOWNSTREAM_DIR = (
    REPO_ROOT
    / "Data"
    / "upstream_snapshot"
    / "results"
    / "warpy_3arm_benchmark"
    / "downstream_grounding"
)


def _load_script(filename: str) -> ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fig1 = _load_script("plot_figure1_workflow_pathology.py")
fig2 = _load_script("plot_figure2_registration_benchmark.py")
fig3 = _load_script("plot_figure3_proxy_vs_expert.py")
fig4 = _load_script("plot_figure4_downstream_single_cell.py")
figS2 = _load_script("plot_figureS2_acrobat_external_val.py")


def _parse_metric_row(summary_md: Path, metric_label: str) -> dict[str, str]:
    """Parse a markdown table row keyed by column header names."""
    header: list[str] | None = None
    for line in summary_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == "Metric":
            header = cells
            continue
        if header is not None and cells[0] == metric_label:
            return dict(zip(header, cells, strict=True))
    raise AssertionError(f"Row {metric_label!r} not found in {summary_md}")


def _extract_float(cell: str) -> float:
    match = re.search(r"-?\d+(?:\.\d+)?", cell)
    assert match is not None, f"No float found in {cell!r}"
    return float(match.group(0))


def test_fig1_source_images_exist() -> None:
    """Confirm real QuPath and QC images used by Figure 1 exist when available."""
    if not (fig1.HE_IMG.is_file() and fig1.QC_PASS_IMG.is_file()):
        pytest.skip(
            "Private institutional QuPath source images are not distributed in the public repository."
        )
    assert fig1.HE_IMG.is_file()
    assert fig1.MERGED_IMG.is_file()
    assert fig1.QC_PASS_IMG.is_file()
    assert fig1.QC_FAIL_IMG.is_file()


def test_safe_wilcoxon_empty() -> None:
    """Empty arrays return 1.0 instead of raising."""
    assert fig2.safe_wilcoxon(np.array([]), np.array([])) == 1.0


def test_safe_wilcoxon_all_zero() -> None:
    """Identical paired arrays return 1.0 instead of raising."""
    vals = np.array([10.0, 20.0, 30.0])
    assert fig2.safe_wilcoxon(vals, vals) == 1.0


def test_safe_wilcoxon_normal_and_nonfinite() -> None:
    """Finite positive paired differences yield a valid p-value below 0.05."""
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan])
    b = np.array([10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 20.0])
    p_val = fig2.safe_wilcoxon(a, b)
    assert 0.0 < p_val < 0.05


def test_fig3_load_paired_data_discordant_cases() -> None:
    """Discordant Intensity Proxy cases match SSOT exactly (P027, not P024)."""
    p_valid, e_piv, merged = fig3.load_paired_data()
    assert len(p_valid) == 11
    assert len(e_piv) == 12
    discordant = sorted(
        merged[(merged["d_proxy"] < 0) & (merged["d_expert"] > 0)].index.tolist()
    )
    assert discordant == ["P005", "P012", "P027", "P028", "P033"]


@pytest.mark.parametrize(
    ("case_id", "summary_file"),
    [
        ("P033", "p033_downstream_summary.md"),
        ("P002", "p002_downstream_summary.md"),
    ],
)
def test_fig4_constants_match_downstream_ssot(case_id: str, summary_file: str) -> None:
    """Figure 4 constants match downstream SSOT summary markdown tables when available."""
    md_path = DOWNSTREAM_DIR / summary_file
    if not md_path.is_file():
        pytest.skip(f"Upstream markdown summary not bundled in public release: {md_path.name}")
    cols = ["Arm A (Manual)", "Pure Rigid", "Arm B (Baseline AI)"]

    comp_row = _parse_metric_row(md_path, "T細胞 組織区画不一致率 (vs Arm C)")
    kappa_row = _parse_metric_row(md_path, "T細胞 組織区画 Cohen's κ (vs Arm C)")
    bound_row = _parse_metric_row(
        md_path, "T細胞 `<= 30 µm` 接触判定不一致率 (vs Arm C)"
    )

    assert fig4.COMPARTMENT_DISCORD[case_id] == [
        _extract_float(comp_row[col]) for col in cols
    ]
    assert fig4.COMPARTMENT_KAPPA[case_id] == [
        _extract_float(kappa_row[col]) for col in cols
    ]
    assert fig4.BOUNDARY_DISCORD[case_id] == [
        _extract_float(bound_row[col]) for col in cols
    ]


def test_fig4_manual10min_matches_public_csv() -> None:
    """Figure 4 10-min Manual constants match the public downstream CSV table."""
    import csv

    csv_path = REPO_ROOT / "data" / "downstream_10min_manual_metrics.csv"
    if not csv_path.is_file():
        pytest.skip("Public downstream_10min_manual_metrics.csv not found.")
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        rows = {row["case_id"]: row for row in csv.DictReader(fh)}
    for case_id in ("P033", "P002"):
        row = rows[case_id]
        assert fig4.COMPARTMENT_DISCORD[case_id][0] == pytest.approx(
            float(row["imm_comp_discord_vs_armC_pct"]), abs=1e-4
        )
        assert fig4.COMPARTMENT_KAPPA[case_id][0] == pytest.approx(
            float(row["imm_comp_kappa_vs_armC"]), abs=1e-4
        )
        assert fig4.BOUNDARY_DISCORD[case_id][0] == pytest.approx(
            float(row["imm_30um_contact_discord_vs_armC_pct"]), abs=1e-4
        )


@pytest.mark.parametrize(
    "png_name",
    [
        "Figure1_v04_workflow_pathology.png",
        "Figure2_v03_registration_benchmark.png",
        "Figure3_v03_proxy_vs_expert.png",
        "Figure4_v03_downstream_single_cell.png",
        "FigureS1_v03_pooled_landmarks.png",
        "FigureS2_v03_acrobat_external_val.png",
    ],
)
def test_current_png_outputs_metadata(png_name: str) -> None:
    """All six active PNG outputs exist, are RGB, non-empty, and 600 dpi when generated."""
    png_path = FIGURES_DIR / png_name
    if not png_path.is_file():
        pytest.skip(f"Pre-rendered PNG not bundled in public release: {png_name}")
    with Image.open(png_path) as im:
        assert im.mode == "RGB"
        assert im.width > 0 and im.height > 0
        dpi = im.info.get("dpi")
        assert dpi is not None
        assert dpi[0] == pytest.approx(600.0, abs=1.0)
        assert dpi[1] == pytest.approx(600.0, abs=1.0)


def test_figS2_acrobat_ssot_counts() -> None:
    """ACROBAT v2 loader matches official SSOT counts, medians, and folding."""
    df, metrics = figS2.load_acrobat_data()
    assert len(df) == 100
    assert (df["fold_pct"] == 0.0).all()
    assert metrics["medianp90s"] == pytest.approx(5902.19, abs=0.05)

    counts = df["tier"].value_counts().to_dict()
    assert counts[figS2.TIER_LOW] == 16
    assert counts[figS2.TIER_MID] == 22
    assert counts[figS2.TIER_HIGH] == 62

    assert df.loc[df["tier"] == figS2.TIER_LOW, "ecc_corr"].median() == pytest.approx(
        0.697, abs=0.001
    )
    assert df.loc[df["tier"] == figS2.TIER_MID, "ecc_corr"].median() == pytest.approx(
        0.670, abs=0.001
    )
    assert df.loc[df["tier"] == figS2.TIER_HIGH, "ecc_corr"].median() == pytest.approx(
        0.328, abs=0.001
    )


def test_figS2_acrobat_ecc_boundary() -> None:
    """Empirical ECC >= 0.65 boundary separates zero severe failures from all 62."""
    df, _ = figS2.load_acrobat_data()

    hi = df[df["ecc_corr"] >= 0.65]
    assert len(hi) == 22
    assert (hi["p90_um"] >= 2000.0).sum() == 0
    assert hi["p90_um"].median() == pytest.approx(523.5, abs=0.5)

    lo = df[df["ecc_corr"] < 0.65]
    assert len(lo) == 78
    assert (lo["p90_um"] >= 2000.0).sum() == 62
    assert lo["p90_um"].median() == pytest.approx(13598.7, abs=0.5)
