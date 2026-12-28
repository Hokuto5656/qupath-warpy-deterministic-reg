# qupath-warpy-deterministic-reg (`v1.0.2`)

Deterministic, folding-free whole-slide pathology registration pipeline for **QuPath** and **Warpy**, accompanying the manuscript:

> **Deterministic Whole-Slide Pathology Registration Built Through LLM-Guided Engineering: Open-Source QuPath Validation and Visual Quality Control**  
> Masasuke Ohno\*, Eiji Ito, Shunichiro Kuramitsu, Shoichi Haimoto, and Mitsugu Fujita\*  
> *Submitted to Bioengineering (MDPI), Special Issue: Generative AI for Biosignal and Medical Imaging Analysis.*

> **Runtime Guarantee:** Large language models (Google Gemini via Google Antigravity) were used **solely offline** during literature synthesis and code prototyping. The frozen registration pipeline contained in this repository makes **zero LLM calls at runtime** and is 100% deterministic and reproducible.

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `registration/auto_warpy_landmarks.py` | Shared OME-TIFF reader, foreground feature builder, and CPU-only coarse-to-fine rigid pre-alignment (`Rigid-Only`). |
| `registration/warpy_armc_engine.py` | Frozen deterministic registration pipeline core (`Proposed`): stain-aware Ruifrok-Johnston + NGF matching, hybrid micro-lumen/corner anchors, relative strain filtering, and Jacobian folding pruning. Exports QuPath/Warpy-compatible TPS JSON transforms. |
| `registration/run_acrobat_armc.py` | ACROBAT external stress-test runner adding 4% border whitening, native-pyramid level mapping, and `AKAZE + RANSAC` 4-DOF similarity fallback when initial rigid correlation falls below 0.25. |
| `benchmark/evaluate_warpy_3arm_benchmark.py` | Automated brightness-correlation proxy and initial 56.8-µm benchmark-grid Jacobian folding audit (superseded for Table 1 by the unified 20-µm audit below). |
| `benchmark/audit_unified_20um_jacobian.py` | Unified 20-µm physical-grid Jacobian folding audit across all 4 methods (`N = 12` held-out cases, 48 transforms; reported in Table 1). |
| `benchmark/evaluate_warpy_3arm_gt.py` | Case-level nonparametric tests, landmark-level nested mixed-effects models, inter-rater ICC, and Bland-Altman evaluation. |
| `benchmark/evaluate_warpy_armA_effort_curve.py` | Controlled BigWarp effort-accuracy curve evaluation (5, 10, and 15 min). |
| `benchmark/evaluate_warpy_downstream_impact.py` | Inverse Warpy transform mapping and single-cell compartment / boundary discordance analysis. |
| `figures/plot_figure*.py` | Manuscript figure generation scripts (600 dpi RGB PNG + vector PDF). |
| `figures/export_p033_p002_4x_qc_overlays.py` | Reproducible two-color (Red = H&E, Cyan = IHC) `4× visual QC` overlay exporter (`1.774 µm/px`). |
| `figures/tests/test_figure_scripts.py` | Pytest regression suite verifying figure metadata and SSOT statistics. |
| `data/` | De-identified summary CSV/JSON tables (internal benchmark summary tables, `stepA`/`stepB` per-case tables, `unified_20um_jacobian_audit.csv`, and ACROBAT external validation metrics). |
| `LLM_DESIGN_PROTOCOL.md` | Auditable offline clinician-LLM design protocol, role division, representative prompt stages, and empirical revisions before code freeze. |

### Terminology Mapping (Manuscript vs. Internal Code Identifiers)

| Manuscript Term | Code / CSV Identifier |
| :--- | :--- |
| `Rigid-Only` | `Rigid`, `Pure Rigid`, `Rigid_Only` |
| `Manual` (BigWarp) | `ArmA`, `LegacyA` |
| `Baseline` | `ArmB` |
| `Proposed` | `ArmC`, `V5` |
| `Intensity Proxy` | `Step A`, `stepA` |
| `Expert Reference` | `Step B`, `stepB`, `external2_clean` |

---

## Requirements

Tested environment:
- **Python** `3.12.10`
- **QuPath** `0.7.0` / **Warpy** `0.5.0` / **Fiji BigWarp** `9.3.1` / **Bio-Formats** `8.0.1`

Install Python dependencies:

```bash
pip install -r requirements.txt
```

---

## Quick Start

1. **Running `Proposed` on your own QuPath project** (exports Warpy-compatible `transform_<moving>_<fixed>.json` files into `project/data/`):
   ```bash
   python registration/auto_warpy_landmarks.py /path/to/project.qpproj \
     --fixed-id 17 --moving-ids 18 --mode armc
   ```
   Use `--all-cases --mode armc` to batch-process all H&E-to-IHC pairs in a project (`--mode armc` selects the frozen `Proposed` pipeline).
2. **Running ACROBAT validation**:
   ```bash
   python registration/run_acrobat_armc.py \
     --csv /path/to/acrobat_validation_points.csv \
     --images_dir /path/to/acrobat_images \
     --out_dir results/acrobat_armc
   ```
3. **Updating local image paths**: Scripts that read raw pyramidal OME-TIFFs (`benchmark/evaluate_warpy_3arm_benchmark.py`, `figures/export_p033_p002_4x_qc_overlays.py`) contain `<PATH_TO_...>` placeholders. Point these to your local OME-TIFF and Warpy JSON directories before running.

---

## Data Availability & Ethics

- **No patient images or personally identifiable data** are stored in this repository.
- Institutional whole-slide pathology images cannot be shared publicly due to patient privacy protections and Institutional Review Board restrictions (**Aichi Cancer Center, protocol code `IR071501`**, application no. `2025-0-526`).
- External ACROBAT validation images are publicly available through the [ACROBAT Grand Challenge](https://acrobat.grand-challenge.org/) (Weitz et al., *Scientific Data* 2023; `doi:10.1038/s41597-023-02422-6`).
- De-identified summary tables needed to verify reported benchmark metrics are included under `data/`.

---

## License

This project is released under the **MIT License** (see [LICENSE](LICENSE)).

## Changelog

- **`v1.0.2`**: Maintenance bug-fix release. Fixed double-warped foreground mask evaluation during coarse 5-degree rigid search (`registration/auto_warpy_landmarks.py`), replaced placeholder default `--preview-dir` with `<project_dir>/warpy_previews`, fixed `bf.knnMatch` tuple unpacking and aligned AKAZE fallback correlation metric to Pearson correlation (`registration/run_acrobat_armc.py`), fixed `REPO_ROOT` resolution in three `benchmark/` scripts, added `figures/output` fallback to `figures/plot_figure4_downstream_single_cell.py`, and guarded private-asset tests in `figures/tests/test_figure_scripts.py` so `pytest` passes cleanly on a fresh clone.
- **`v1.0.1`**: Added unified 20-µm Jacobian audit (`benchmark/audit_unified_20um_jacobian.py`, `data/unified_20um_jacobian_audit.csv`), `LLM_DESIGN_PROTOCOL.md`, and calibrated Figure 1–4 scripts (`r39`).
- **`v1.0.0`**: Initial public release accompanying the *Bioengineering* submission.

## Citation

If you use this code, please cite the accompanying *Bioengineering* manuscript (DOI to be added upon publication).
