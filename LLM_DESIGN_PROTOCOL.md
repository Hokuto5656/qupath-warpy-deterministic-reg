# Offline LLM-Guided Design Protocol and Audit Summary

This document summarizes the offline clinician-LLM workflow used to design, screen, and freeze the deterministic QuPath/Warpy registration pipeline (`Proposed`) described in *Deterministic Whole-Slide Pathology Registration Built Through LLM-Guided Engineering: Open-Source QuPath Validation and Visual Quality Control*.

## 1. Environment and Strict Runtime Boundary

- **Offline development tooling**: Google Gemini family large language models accessed via Google Antigravity (Google LLC, Mountain View, CA, USA; accessed December 2026).
- **Runtime execution**: Zero LLM calls, zero external API dependencies, and zero stochastic deep-learning inference. The frozen pipeline (`registration/warpy_armc_engine.py`) runs in deterministic CPU-only Python (v3.12.10), OpenCV (v4.12.0), NumPy, and SciPy, exporting standard Warpy/BigWarp sparse thin-plate spline (TPS) JSON transforms for QuPath (v0.7.0).

## 2. Division of Roles (Human Clinician vs. Offline LLM)

| Stage | Human Clinician (Domain & Governance) | Offline LLM (Synthesis & Prototyping) | Auditable Artifact |
| :--- | :--- | :--- | :--- |
| **1. Problem & Geometric Hypothesis** | Defined clinical workflow constraints (routine 4-µm FFPE serial sections in QuPath without dedicated registration engineers) and formulated the orthogonal circular micro-lumen hypothesis ($\Delta xy = \Delta z \tan\theta$). | Formalized the geometric drift analysis and mapped it to Level-1 (4×) morphological filter criteria. | Internal design memo (3 Dec 2026) |
| **2. Literature Synthesis** | Manually searched PubMed and selected two complementary review hubs: Weitz et al. (*Med Image Anal* 2024) and Elhaminia et al. (*J Pathol Inform* 2025). | Decomposed the two hubs into five classical Python/OpenCV candidate modules compatible with Warpy sparse TPS JSON. | Literature synthesis report (5 Dec 2026); `Supplementary Table S1A` |
| **3. Prototyping & Ablation** | Enforced strict development/test split (5 development cases / 10 pairs vs. 12 held-out test cases) and executed all ablation runs. | Implemented modular prototypes for all five candidates and the 7-variant development-set ablation harness. | `ablation_summary.csv`; `Supplementary Table S1B` |
| **4. Audit, Pruning & Freeze** | Reviewed empirical failure modes, discarded two harmful candidates and one inactive step, and froze all parameters before touching held-out test slides. | Refactored the three retained modules into the standalone deterministic runtime pipeline (`warpy_armc_engine.py`). | Frozen `v1.0.0` release (`registration/warpy_armc_engine.py`) |

## 3. Representative Offline Prompt Structure

1. **Literature decomposition**: *From Weitz et al. (2024) and Elhaminia et al. (2025), extract classical, deterministic, CPU-only registration techniques that can be implemented in standard Python/OpenCV/SciPy and exported as Warpy/BigWarp-compatible sparse TPS JSON without GPU or dense deep-learning dependencies.*
2. **Domain-grounded anchor design**: *Translate the orthogonal circular micro-lumen hypothesis ($\Delta xy = \Delta z \tan\theta$) into a 4× (Level 1) circular lumen detector with stained wall-ring validation to reject adipose vacuoles and air bubbles, paired with area-adaptive perimeter and gap-filling interior corner anchors.*
3. **Development-set ablation harness**: *Build a reproducible ablation script comparing the heuristic baseline against each candidate module on the 5-case (10-pair) development set using 8× proxy error, 8× tissue IoU, Jacobian folding ($\det J \le 0$), and runtime, with zero access to the 12 held-out test cases.*
4. **Pruning and freeze**: *Remove candidates that degrade development-set accuracy or fail to trigger, verify zero Jacobian folding across all development pairs, and freeze the final deterministic script with no runtime LLM dependencies.*

## 4. Human Audits and Modifications Applied to LLM Prototypes

- **Stain-aware intensity blending**: Pure hematoxylin deconvolution risked signal drop in lightly stained regions; the final retained module blends `0.65 × H_norm + 0.35 × inv_gray` before CLAHE and symmetric normalized gradient field (NGF) matching (`0.6 × NCC + 0.4 × NGF`).
- **Candidate rejection — MIND descriptor**: Head-to-head development-set testing degraded median proxy error relative to `Baseline` (`49.25` vs. `47.79 µm`) and was discarded.
- **Candidate rejection — strict bidirectional consistency (`max_fb_um = 18 µm`)**: Over-pruned roughly 35% of valid landmarks (median `42.5` rejected/pair) and worsened median proxy error from `39.90` to `49.55 µm`; discarded.
- **Removal of inactive moving-side 4× lumen snapping**: Empirical audit showed `0/10` triggers on multiplex brightfield IHC development pairs; removed to reduce runtime overhead.
- **Mandatory folding guards**: Adding dense 4× lumen anchors alone reduced median proxy error to `39.90 µm` but introduced local tissue folding (`0.0564%`, $\min \det J = -0.164$). Adding relative strain filtering (`<= 0.22`) and iterative TPS Jacobian pruning eliminated folding (`0.0000%`, $\min \det J = 0.720$) and reached `38.25 µm` median development error prior to freeze.
