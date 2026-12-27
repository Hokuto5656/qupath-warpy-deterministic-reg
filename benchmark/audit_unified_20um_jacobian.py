#!/usr/bin/env python3
"""Unified 20-um physical-grid Jacobian folding audit across all 4 methods.

Evaluates 48 Warpy TPS transforms (N = 12 held-out cases) on an identical 20-um
(0.02 mm) physical grid using central-difference Jacobian determinants
(eps = 1e-4 mm), matching evaluate_warpy_armA_effort_curve.compute_20um_jacobian.

Update the <PATH_TO_...> placeholders below before running against local data.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_warpy_3arm_benchmark import parse_warpy_json

UP_BENCH = Path("<PATH_TO_WARPY_3ARM_BENCHMARK_DIR>")


def compute_20um_jacobian_chunked(
    wobj: dict, chunk_size: int = 50000
) -> tuple[float, float]:
    """Compute folding (%) and min det(J) on a 20-um grid in cache-friendly chunks."""
    src_mm = wobj["src_mm"]
    tps = wobj["tps"]
    x0, x1 = float(src_mm[:, 0].min()), float(src_mm[:, 0].max())
    y0, y1 = float(src_mm[:, 1].min()), float(src_mm[:, 1].max())
    xs = np.arange(x0 + 0.5, x1 - 0.5, 0.02)
    ys = np.arange(y0 + 0.5, y1 - 0.5, 0.02)
    if len(xs) < 2 or len(ys) < 2:
        return 0.0, 1.0
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    eps = 1e-4
    n_total = len(pts)
    n_fold = 0
    min_det = float("inf")
    for start in range(0, n_total, chunk_size):
        sub = pts[start : start + chunk_size]
        dx = (tps(sub + [eps, 0.0]) - tps(sub - [eps, 0.0])) / (2.0 * eps)
        dy = (tps(sub + [0.0, eps]) - tps(sub - [0.0, eps])) / (2.0 * eps)
        detj = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
        n_fold += int(np.sum(detj <= 0.0))
        cmin = float(np.min(detj))
        min_det = min(min_det, cmin)
    return round(100.0 * n_fold / n_total, 4), round(min_det, 4)


def eval_case(args: tuple[str, str, str, str]) -> list[dict]:
    """Evaluate Rigid-Only, 10-min Manual, Baseline, and Proposed for one case."""
    cid, p10, pb, pc = args
    f10, j10 = compute_20um_jacobian_chunked(parse_warpy_json(Path(p10)))
    fb, jb = compute_20um_jacobian_chunked(parse_warpy_json(Path(pb)))
    fc, jc = compute_20um_jacobian_chunked(parse_warpy_json(Path(pc)))
    print(
        f"Done {cid}: Manual={j10:.4f} (fold={f10}), "
        f"Baseline={jb:.4f} (fold={fb}), Proposed={jc:.4f} (fold={fc})",
        flush=True,
    )
    return [
        {
            "case_id": cid,
            "method": "Rigid-Only",
            "fold_pct_20um": 0.0,
            "min_det_j_20um": 1.0,
        },
        {
            "case_id": cid,
            "method": "10-min Manual",
            "fold_pct_20um": f10,
            "min_det_j_20um": j10,
        },
        {
            "case_id": cid,
            "method": "Baseline",
            "fold_pct_20um": fb,
            "min_det_j_20um": jb,
        },
        {
            "case_id": cid,
            "method": "Proposed",
            "fold_pct_20um": fc,
            "min_det_j_20um": jc,
        },
    ]


def main() -> None:
    """Run the unified 20-um Jacobian audit and write unified_20um_jacobian_audit.csv."""
    log_df = pd.read_csv(
        UP_BENCH / "armA_rebenchmark_12cases" / "armA_rebenchmark_log.csv"
    )
    log_df = log_df.drop_duplicates(subset=["case_id", "stage"], keep="last")
    arm_b_meta = pd.read_csv(UP_BENCH / "armB_summary.csv")
    arm_c_meta = pd.read_csv(UP_BENCH / "armC_summary.csv")
    cases = sorted(log_df["case_id"].unique())

    jobs = []
    for cid in cases:
        r10 = log_df[(log_df["case_id"] == cid) & (log_df["stage"] == "10min")].iloc[-1]
        rb = arm_b_meta[arm_b_meta["case_id"] == cid].iloc[0]
        rc = arm_c_meta[arm_c_meta["case_id"] == cid].iloc[0]
        jobs.append(
            (
                cid,
                str(r10["saved_json_path"]),
                str(
                    UP_BENCH
                    / "armB_transforms"
                    / f"transform_{int(rb['moving_id'])}_{int(rb['fixed_id'])}.json"
                ),
                str(
                    UP_BENCH
                    / "armC_transforms"
                    / f"transform_{int(rc['moving_id'])}_{int(rc['fixed_id'])}.json"
                ),
            )
        )

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(eval_case, jobs):
            rows.extend(res)

    df = pd.DataFrame(rows)
    out = (
        Path(__file__).resolve().parents[1] / "data" / "unified_20um_jacobian_audit.csv"
    )
    df.to_csv(out, index=False)
    print("\n=== Unified 20-um Grid Summary (N=12 cases, 48 transforms) ===")
    for m in ["Rigid-Only", "10-min Manual", "Baseline", "Proposed"]:
        g = df[df["method"] == m]
        print(
            f"{m:15s}: max_fold={g['fold_pct_20um'].max():.4f}%, "
            f"min_det_j={g['min_det_j_20um'].min():.4f}, "
            f"median_min_det_j={g['min_det_j_20um'].median():.4f}"
        )


if __name__ == "__main__":
    main()
