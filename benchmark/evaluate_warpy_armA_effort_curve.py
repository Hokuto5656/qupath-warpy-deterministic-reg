#!/usr/bin/env python3
r"""
Evaluate Arm A Effort-Accuracy curve (~4 min baseline -> 10 min -> 15 min) on representative cases (P033, P024).

Uses clean external 2-rater GT (stepB_external2_clean_gt_per_point.csv, 16/16 pts per case) as primary,
plus 3-rater clean consensus (stepB_clean3_consensus_gt_per_point.csv) as supporting sensitivity.
Works cleanly even if only base_4min exists (dry-run mode) or after 10min/15min JSONs are recorded.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_warpy_3arm_benchmark import parse_warpy_json, warp_points_fixed_to_moving_lvl

OUT_DIR = REPO_ROOT / "results" / "warpy_3arm_benchmark"
EFFORT_DIR = OUT_DIR / "armA_effort_curve"

CASES = [
    {"case_id": "P033", "tumor": "Lung_met", "fixed_id": 17, "moving_id": 18, "base_sec": 227.0},
    {"case_id": "P024", "tumor": "GI_met", "fixed_id": 13, "moving_id": 14, "base_sec": 245.0},
]


def compute_20um_jacobian(wobj: dict) -> tuple[float, float]:
    """Evaluate TPS Jacobian determinant on a dense 20 um (0.02 mm) physical grid inside landmark hull."""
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
    dx = (tps(pts + [eps, 0.0]) - tps(pts - [eps, 0.0])) / (2.0 * eps)
    dy = (tps(pts + [0.0, eps]) - tps(pts - [0.0, eps])) / (2.0 * eps)
    detj = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
    return round(100.0 * float(np.mean(detj <= 0.0)), 4), round(float(np.min(detj)), 4)


def load_log_timings() -> dict[tuple[str, str], dict]:
    log_csv = EFFORT_DIR / "armA_effort_curve_log.csv"
    out = {}
    if not log_csv.exists():
        return out
    df = pd.read_csv(log_csv)
    for _, r in df.iterrows():
        out[(str(r["case_id"]), str(r["stage"]))] = {
            "cum_sec": float(r["cum_sec"]),
            "added_sec": float(r["added_sec"]),
            "manual_paired_pts": int(r["manual_paired_pts"]),
        }
    return out


def eval_points_tre(df_pts: pd.DataFrame, wobj: dict, px_um_m: float) -> np.ndarray:
    f_pts = df_pts[["fx0", "fy0"]].to_numpy(dtype=np.float64)
    m_gt = df_pts[["mx0_gt", "my0_gt"]].to_numpy(dtype=np.float64)
    pred = warp_points_fixed_to_moving_lvl(f_pts, 1.0, 1.0, wobj)
    return np.hypot(pred[:, 0] - m_gt[:, 0], pred[:, 1] - m_gt[:, 1]) * px_um_m


def main() -> None:
    EFFORT_DIR.mkdir(parents=True, exist_ok=True)
    df_ext2 = pd.read_csv(OUT_DIR / "stepB_external2_clean_gt_per_point.csv")
    df_c3 = pd.read_csv(OUT_DIR / "stepB_clean3_consensus_gt_per_point.csv")
    df_auto = pd.read_csv(OUT_DIR / "auto_run_summary.csv")
    log_map = load_log_timings()

    # px_um_m lookup from blind manifest
    man_txt = (OUT_DIR / "gt_192_pack_rater1" / "manifest.js").read_text(encoding="utf-8")
    man_obj = json.loads(man_txt[len("window.GT_MANIFEST = "):].rstrip().rstrip(";"))
    px_map = {it["id"]: float(it["px_um_m"]) for it in man_obj["items"]}

    rows = []
    for cinfo in CASES:
        cid = cinfo["case_id"]
        fid, mid = cinfo["fixed_id"], cinfo["moving_id"]
        sub2 = df_ext2[df_ext2["case_id"] == cid].copy()
        sub3 = df_c3[df_c3["case_id"] == cid].copy()
        px_m = px_map[sub2["item_id"].iloc[0]]

        # Reference arms (Pure Rigid, Arm B, Arm C)
        rt_b = float(df_auto[(df_auto["case_id"] == cid) & (df_auto["mode"] == "armb")]["runtime_sec"].iloc[0])
        rt_c = float(df_auto[(df_auto["case_id"] == cid) & (df_auto["mode"] == "armc")]["runtime_sec"].iloc[0])

        for ref_lbl, col_tre, rt_s, pts_n, fold_p, min_j in [
            ("Pure_Rigid", "tre_Rigid_um", 0.0, 0, 0.0, 1.0),
            ("ArmB_Auto", "tre_ArmB_um", rt_b, len(parse_warpy_json(OUT_DIR / "armB_transforms" / f"transform_{mid}_{fid}.json")["src_mm"]) - 4, *compute_20um_jacobian(parse_warpy_json(OUT_DIR / "armB_transforms" / f"transform_{mid}_{fid}.json"))),
            ("ArmC_Auto", "tre_ArmC_um", rt_c, len(parse_warpy_json(OUT_DIR / "armC_transforms" / f"transform_{mid}_{fid}.json")["src_mm"]) - 4, *compute_20um_jacobian(parse_warpy_json(OUT_DIR / "armC_transforms" / f"transform_{mid}_{fid}.json"))),
        ]:
            v2 = sub2[col_tre].to_numpy()
            v3 = sub3[col_tre].to_numpy()
            rows.append({
                "case_id": cid, "tumor": cinfo["tumor"], "method_or_stage": ref_lbl,
                "runtime_sec": round(rt_s, 1), "runtime_min": round(rt_s / 60.0, 2),
                "active_pts": pts_n, "fold_20um_pct": fold_p, "min_det_j_20um": min_j,
                "ext2_n_pts": len(v2), "ext2_med_um": round(float(np.median(v2)), 2),
                "ext2_iqr_um": round(float(np.percentile(v2, 75) - np.percentile(v2, 25)), 2),
                "ext2_p90_um": round(float(np.percentile(v2, 90)), 2),
                "ext2_pct_le30": round(float(100.0 * np.mean(v2 <= 30.0)), 1),
                "clean3_med_um": round(float(np.median(v3)), 2),
                "clean3_pct_le30": round(float(100.0 * np.mean(v3 <= 30.0)), 1),
                "speed_ratio_vs_armC": round(rt_s / rt_c, 2) if rt_s > 0 else 0.0,
            })

        # Arm A checkpoints: base_4min, 10min, 15min
        candidates = [
            ("ArmA_base_4min", OUT_DIR / "armA_transforms" / f"transform_{mid}_{fid}.json", cinfo["base_sec"]),
            ("ArmA_10min", EFFORT_DIR / f"{cid}_10min_transform_{mid}_{fid}.json", log_map.get((cid, "10min"), {}).get("cum_sec", 600.0)),
            ("ArmA_15min", EFFORT_DIR / f"{cid}_15min_transform_{mid}_{fid}.json", log_map.get((cid, "15min"), {}).get("cum_sec", 900.0)),
        ]
        for stg, jp, rsec in candidates:
            if not jp.exists():
                continue
            wobj = parse_warpy_json(jp)
            v2 = eval_points_tre(sub2, wobj, px_m)
            v3 = eval_points_tre(sub3, wobj, px_m)
            fold_p, min_j = compute_20um_jacobian(wobj)
            pts_n = max(0, len(wobj["src_mm"]) - 4)
            rows.append({
                "case_id": cid, "tumor": cinfo["tumor"], "method_or_stage": stg,
                "runtime_sec": round(rsec, 1), "runtime_min": round(rsec / 60.0, 2),
                "active_pts": pts_n, "fold_20um_pct": fold_p, "min_det_j_20um": min_j,
                "ext2_n_pts": len(v2), "ext2_med_um": round(float(np.median(v2)), 2),
                "ext2_iqr_um": round(float(np.percentile(v2, 75) - np.percentile(v2, 25)), 2),
                "ext2_p90_um": round(float(np.percentile(v2, 90)), 2),
                "ext2_pct_le30": round(float(100.0 * np.mean(v2 <= 30.0)), 1),
                "clean3_med_um": round(float(np.median(v3)), 2),
                "clean3_pct_le30": round(float(100.0 * np.mean(v3 <= 30.0)), 1),
                "speed_ratio_vs_armC": round(rsec / rt_c, 2),
            })

    df_out = pd.DataFrame(rows)
    csv_out = EFFORT_DIR / "armA_effort_curve_metrics.csv"
    df_out.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # Markdown report
    md_lines = [
        "# Arm A 手動 Effort-Accuracy 曲線検証レポート (`P033`, `P024`) `[FACT: 実測]`",
        "",
        "- **主 GT**: `stepB_external2_clean_gt_per_point.csv`（外部独立 2 名 `Rater_2 + Kuramitsu`, 各症例 16/16 点）",
        "- **補助 GT**: `stepB_clean3_consensus_gt_per_point.csv`（適正 3 名合議, 各症例 16/16 点）",
        "",
        "| Case | Method / Stage | Time (min / sec) | Active Manual/Tissue Pts | Ext2 Med (µm) | Ext2 P90 (µm) | Ext2 `<=30 µm` | Clean3 Med (µm) | 20 µm Fold% (min detJ) | vs Arm C Time |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_out.iterrows():
        md_lines.append(
            f"| {r['case_id']} | `{r['method_or_stage']}` | {r['runtime_min']:.2f}m ({r['runtime_sec']:.0f}s) | {int(r['active_pts'])} | "
            f"**{r['ext2_med_um']:.2f}** | {r['ext2_p90_um']:.2f} | {r['ext2_pct_le30']:.1f}% | {r['clean3_med_um']:.2f} | "
            f"{r['fold_20um_pct']:.2f}% ({r['min_det_j_20um']:.3f}) | {r['speed_ratio_vs_armC']:.1f}x |"
        )
    md_path = EFFORT_DIR / "armA_effort_curve_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Plot 2-panel Effort-Accuracy figure
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    for ax, cinfo in zip(axes, CASES):
        cid = cinfo["case_id"]
        sub = df_out[df_out["case_id"] == cid]
        arma_sub = sub[sub["method_or_stage"].str.startswith("ArmA_")].sort_values("runtime_sec")
        armc_row = sub[sub["method_or_stage"] == "ArmC_Auto"].iloc[0]
        armb_row = sub[sub["method_or_stage"] == "ArmB_Auto"].iloc[0]
        rig_row = sub[sub["method_or_stage"] == "Pure_Rigid"].iloc[0]

        ax.axhline(30.0, color="#ef4444", linestyle="--", linewidth=1.1, label="30 µm paracrine threshold")
        ax.axhline(rig_row["ext2_med_um"], color="#7f8c8d", linestyle=":", linewidth=1.3, label=f"Pure Rigid ({rig_row['ext2_med_um']:.1f} µm)")
        ax.axhline(armb_row["ext2_med_um"], color="#DD8452", linestyle="-.", linewidth=1.3, label=f"Arm B ({armb_row['ext2_med_um']:.1f} µm, {armb_row['runtime_sec']:.0f}s)")
        ax.axhline(armc_row["ext2_med_um"], color="#55A868", linestyle="-", linewidth=1.6, alpha=0.75, label=f"Arm C ({armc_row['ext2_med_um']:.1f} µm, {armc_row['runtime_sec']:.0f}s)")
        ax.scatter([armc_row["runtime_min"]], [armc_row["ext2_med_um"]], color="#55A868", marker="D", s=110, edgecolor="black", zorder=5)

        xs = arma_sub["runtime_min"].to_numpy()
        ys = arma_sub["ext2_med_um"].to_numpy()
        ax.plot(xs, ys, color="#4C72B0", marker="o", markersize=8, linewidth=2.2, label="Arm A Manual Effort Curve", zorder=4)
        for _, rr in arma_sub.iterrows():
            y_val = float(rr["ext2_med_um"])
            y_off = -24 if y_val < 30.0 else 10
            ax.annotate(
                f"{int(rr['active_pts'])} pts\n({y_val:.1f} µm)",
                (rr["runtime_min"], y_val),
                textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=8, color="#1e3a8a",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
            )

        ax.set_xlim(0, max(17.5, float(xs.max()) + 2.0))
        ax.set_ylim(0, max(95.0, float(ys.max()) * 1.22))
        ax.set_xlabel("Cumulative Operator / Compute Time (min)")
        ax.set_ylabel("Median External-2 GT TRE (µm)")
        ax.set_title(f"{cid} ({cinfo['tumor']}): Manual Effort vs. Automated Arm C")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = EFFORT_DIR / "fig_armA_effort_accuracy_curve.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {csv_out}\nSaved: {md_path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
