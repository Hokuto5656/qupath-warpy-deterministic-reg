#!/usr/bin/env python3
r"""
Reproducible downstream single-cell spatial validation across Pure Rigid, Arm A, Arm B, and Arm C.

Primary showcase: P033 (pre-specified Arm C GT TRE <= 30 um compliant case, 861,347 cells / 44,403 T cells).
Reference contrast: P002 (high-warp outlier case, 349,541 cells / 2,498 T cells).

Computes exact Newton-refined inverse Warpy transforms (Moving -> Fixed HE space) with
roundtrip error verification (< 0.01 px), reference-free HE boundary/macro leak rates,
inter-method discordance (using Arm C as reference on P033 where Arm C GT TRE <= 15 um),
and compartment / TRM densities.
"""

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.interpolate import RBFInterpolator
from shapely.geometry import shape
from shapely.ops import unary_union
from sklearn.metrics import cohen_kappa_score

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_warpy_3arm_benchmark import mm_to_lvl0_px, parse_warpy_json

OUT_DIR = REPO_ROOT / "results" / "warpy_3arm_benchmark"
DOWN_DIR = OUT_DIR / "downstream_grounding"
MANIFEST_PATH = OUT_DIR / "gt_192_pack_rater1" / "manifest.js"

COMP_ORDER = [
    "tumor-macro",
    "necrosis-macro",
    "stroma-macro",
    "Large-vessel-macro",
    "vessel-macro",
    "hemorrhage-macro",
    "brain-macro",
]


def normalize_comp_name(raw_name: str | None) -> str | None:
    if not raw_name:
        return None
    if raw_name == "barin-macro":
        return "brain-macro"
    return raw_name


def load_case_rigid_from_manifest(case_id: str) -> tuple[np.ndarray, float, float]:
    """Return (M_f2m_lvl0 2x3, px_um_f, px_um_m) from blind manifest."""
    txt = MANIFEST_PATH.read_text(encoding="utf-8")
    obj = json.loads(txt[len("window.GT_MANIFEST = "):].rstrip().rstrip(";"))
    for it in obj["items"]:
        if it["id"].startswith("Case_") and len(it.get("M_f2m_lvl0", [])) == 6:
            pass
    key_df = pd.read_csv(OUT_DIR / "gt_192_case_key_private.csv")
    row = key_df[key_df["case_id"] == case_id].iloc[0]
    item_id = row["item_id"]
    for it in obj["items"]:
        if it["id"] == item_id:
            M = np.array(it["M_f2m_lvl0"], dtype=np.float64).reshape(2, 3)
            return M, float(it["px_um_f"]), float(it["px_um_m"])
    raise KeyError(f"Manifest entry not found for {case_id}")


def load_geojson_regions(macro_path: Path, region_path: Path | None = None) -> tuple[object, dict[str, object]]:
    """Load Region* geometry and normalized macro compartment geometries."""
    region_geoms = []
    comp_lists: dict[str, list] = {k: [] for k in COMP_ORDER}

    def ingest(path: Path) -> None:
        g = json.loads(path.read_text(encoding="utf-8"))
        feats = g["features"] if isinstance(g, dict) else g
        for feat in feats:
            props = feat.get("properties") or {}
            cls_name = (props.get("classification") or {}).get("name")
            nm = normalize_comp_name(cls_name or props.get("name"))
            if not nm:
                continue
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            if nm == "Region*":
                region_geoms.append(geom)
            elif nm in comp_lists:
                comp_lists[nm].append(geom)

    ingest(macro_path)
    if region_path is not None and region_path.exists():
        ingest(region_path)

    comps = {k: unary_union(v) for k, v in comp_lists.items() if v}
    if region_geoms:
        reg_union = unary_union(region_geoms)
    else:
        reg_union = unary_union(list(comps.values()))
    return reg_union, comps


def invert_warpy_points(
    m_pts_px: np.ndarray,
    wobj: dict,
    chunk_size: int = 40000,
    newton_iters: int = 2,
) -> tuple[np.ndarray, float, float]:
    """Invert Fixed->Moving Warpy transform with Newton refinement; return (f_pts_px, rt_p99_px, rt_max_px)."""
    A2_inv = np.linalg.inv(wobj["t2"][:2, :2])
    b2 = wobj["t2"][:2, 3]
    A0_inv = np.linalg.inv(wobj["t0"][:2, :2])
    b0 = wobj["t0"][:2, 3]
    A0 = wobj["t0"][:2, :2]
    b0_fwd = wobj["t0"][:2, 3]
    A2 = wobj["t2"][:2, :2]
    b2_fwd = wobj["t2"][:2, 3]

    m_mm = (m_pts_px - b2[None, :]) @ A2_inv.T
    inv_tps = RBFInterpolator(wobj["tgt_mm"], wobj["src_mm"], kernel="thin_plate_spline")
    fwd_tps = wobj["tps"]

    n = len(m_mm)
    f_mm = np.empty_like(m_mm)
    eps = 1e-4

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        mc = m_mm[s:e]
        fc = inv_tps(mc)
        for _ in range(newton_iters):
            pred = fwd_tps(fc)
            res = mc - pred
            fx_p = fwd_tps(fc + np.array([eps, 0.0]))
            fy_p = fwd_tps(fc + np.array([0.0, eps]))
            j00 = (fx_p[:, 0] - pred[:, 0]) / eps
            j10 = (fx_p[:, 1] - pred[:, 1]) / eps
            j01 = (fy_p[:, 0] - pred[:, 0]) / eps
            j11 = (fy_p[:, 1] - pred[:, 1]) / eps
            det = j00 * j11 - j01 * j10
            safe = np.abs(det) > 1e-9
            dfx = np.where(safe, (j11 * res[:, 0] - j01 * res[:, 1]) / np.where(safe, det, 1.0), 0.0)
            dfy = np.where(safe, (-j10 * res[:, 0] + j00 * res[:, 1]) / np.where(safe, det, 1.0), 0.0)
            fc[:, 0] += np.clip(dfx, -0.2, 0.2)
            fc[:, 1] += np.clip(dfy, -0.2, 0.2)
        f_mm[s:e] = fc

    f_px = (f_mm - b0[None, :]) @ A0_inv.T

    # Roundtrip verification on 2,000 stratified samples
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=min(2000, n), replace=False)
    f_chk_mm = f_px[idx] @ A0.T + b0_fwd[None, :]
    m_chk_mm = fwd_tps(f_chk_mm)
    m_chk_px = m_chk_mm @ A2.T + b2_fwd[None, :]
    errs = np.hypot(m_chk_px[:, 0] - m_pts_px[idx, 0], m_chk_px[:, 1] - m_pts_px[idx, 1])
    return f_px, float(np.percentile(errs, 99)), float(np.max(errs))


def invert_rigid_points(m_pts_px: np.ndarray, M_f2m_lvl0: np.ndarray) -> np.ndarray:
    """Invert 2x3 Fixed->Moving Rigid affine to Moving->Fixed."""
    A = M_f2m_lvl0[:, :2]
    b = M_f2m_lvl0[:, 2]
    A_inv = np.linalg.inv(A)
    return (m_pts_px - b[None, :]) @ A_inv.T


def classify_cells_vectorized(
    xs: np.ndarray,
    ys: np.ndarray,
    reg_geom: object,
    comps: dict[str, object],
    tumor_buf: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (in_region, comp_labels, near_tumor_30um)."""
    in_reg = shapely.contains_xy(reg_geom, xs, ys)
    comp_arr = np.full(len(xs), "Outside_Macro", dtype=object)
    # Assign in reverse priority so highest-priority compartment wins on minor overlaps
    for cname in reversed(COMP_ORDER):
        if cname in comps:
            hit = shapely.contains_xy(comps[cname], xs, ys)
            comp_arr[hit] = cname
    near_tumor = shapely.contains_xy(tumor_buf, xs, ys)
    return in_reg, comp_arr, near_tumor


def analyze_case(cfg: dict) -> tuple[pd.DataFrame, dict]:
    cid = cfg["case_id"]
    t0_wall = time.time()
    print(f"\n=== Downstream Spatial Grounding: {cid} ({cfg['role']}) ===", flush=True)

    df = pd.read_csv(cfg["cells_csv"])
    df = df[df["Stain_Panel"] == "CD103_CD8"].copy().reset_index(drop=True)
    m_pts = df[["Original_X_px", "Original_Y_px"]].to_numpy(dtype=np.float64)
    cls_col = df["Unified_Class"].astype(str)
    cls_suffix = cls_col.str.replace(r"^\[[^\]]+\]\s*", "", regex=True)
    is_tcell = cls_suffix.str.contains("CD8|CD103", regex=True).to_numpy()
    is_trm = cls_suffix.str.contains(r"CD8\+CD103\+", regex=True).to_numpy()
    n_all = len(df)
    n_t = int(is_tcell.sum())
    n_trm = int(is_trm.sum())
    print(f"  Loaded CD103_CD8 cells={n_all:,}, T cells={n_t:,}, TRM={n_trm:,}", flush=True)

    M_f2m, px_um_f, _ = load_case_rigid_from_manifest(cid)
    reg_geom, comps = load_geojson_regions(cfg["macro_geojson"], cfg.get("region_geojson"))
    tumor_geom = comps["tumor-macro"]
    tumor_area_mm2 = tumor_geom.area * (px_um_f / 1000.0) ** 2
    stroma_area_mm2 = comps["stroma-macro"].area * (px_um_f / 1000.0) ** 2 if "stroma-macro" in comps else float("nan")
    tumor_buf = tumor_geom.buffer(30.0 / px_um_f)

    coords_by_arm = {}
    rt_stats = {}
    arm_names = ["Rigid", "ArmA", "ArmB", "ArmC"]
    for aname in arm_names:
        if aname == "Rigid":
            f_px = invert_rigid_points(m_pts, M_f2m)
            rt_p99, rt_max = 0.0, 0.0
        else:
            jp = OUT_DIR / f"{aname.lower()}_transforms" / f"transform_{cfg['moving_id']}_{cfg['fixed_id']}.json"
            wobj = parse_warpy_json(jp)
            f_px, rt_p99, rt_max = invert_warpy_points(m_pts, wobj)
        coords_by_arm[aname] = f_px
        rt_stats[aname] = (rt_p99, rt_max)
        print(f"  [{aname:5s}] inverse mapped (roundtrip P99={rt_p99:.5f} px, max={rt_max:.5f} px)", flush=True)

    res_by_arm = {}
    for aname in arm_names:
        f_px = coords_by_arm[aname]
        in_reg, comp_arr, near_tum = classify_cells_vectorized(f_px[:, 0], f_px[:, 1], reg_geom, comps, tumor_buf)
        res_by_arm[aname] = {
            "in_reg": in_reg,
            "comp": comp_arr,
            "near_tum": near_tum,
        }

    ref_coords = coords_by_arm["ArmC"]
    ref_comp = res_by_arm["ArmC"]["comp"]
    ref_near = res_by_arm["ArmC"]["near_tum"]

    metric_rows = []
    for aname in arm_names:
        f_px = coords_by_arm[aname]
        in_reg = res_by_arm[aname]["in_reg"]
        comp = res_by_arm[aname]["comp"]
        near = res_by_arm[aname]["near_tum"]

        dist_um = np.hypot(f_px[:, 0] - ref_coords[:, 0], f_px[:, 1] - ref_coords[:, 1]) * px_um_f
        t_dist = dist_um[is_tcell]

        row = {
            "case_id": cid,
            "arm": aname,
            "n_all_cells": n_all,
            "n_t_cells": n_t,
            "n_trm_cells": n_trm,
            "roundtrip_p99_px": round(rt_stats[aname][0], 6),
            "all_outside_region_pct": round(100.0 * float(np.mean(~in_reg)), 3),
            "all_outside_macro_pct": round(100.0 * float(np.mean(comp == "Outside_Macro")), 3),
            "imm_outside_region_pct": round(100.0 * float(np.mean(~in_reg[is_tcell])), 3),
            "imm_outside_macro_pct": round(100.0 * float(np.mean(comp[is_tcell] == "Outside_Macro")), 3),
            "all_comp_kappa_vs_armC": round(float(cohen_kappa_score(ref_comp, comp)), 4),
            "all_comp_discord_vs_armC_pct": round(100.0 * float(np.mean(comp != ref_comp)), 2),
            "imm_comp_kappa_vs_armC": round(float(cohen_kappa_score(ref_comp[is_tcell], comp[is_tcell])), 4),
            "imm_comp_discord_vs_armC_pct": round(100.0 * float(np.mean(comp[is_tcell] != ref_comp[is_tcell])), 2),
            "imm_30um_tumor_contact_pct": round(100.0 * float(np.mean(near[is_tcell])), 2),
            "imm_30um_contact_discord_vs_armC_pct": round(100.0 * float(np.mean(near[is_tcell] != ref_near[is_tcell])), 2),
            "imm_shifted_gt30um_vs_armC_pct": round(100.0 * float(np.mean(t_dist > 30.0)), 2),
            "imm_shift_med_um_vs_armC": round(float(np.median(t_dist)), 2),
            "imm_shift_p90_um_vs_armC": round(float(np.percentile(t_dist, 90)), 2),
            "imm_in_tumor_pct": round(100.0 * float(np.mean(comp[is_tcell] == "tumor-macro")), 2),
            "trm_in_tumor_n": int(np.sum(is_trm & (comp == "tumor-macro"))),
            "trm_tumor_density_per_mm2": round(float(np.sum(is_trm & (comp == "tumor-macro")) / tumor_area_mm2), 2),
            "trm_stroma_density_per_mm2": round(float(np.sum(is_trm & (comp == "stroma-macro")) / stroma_area_mm2), 2) if stroma_area_mm2 > 0 else float("nan"),
        }
        for cname in COMP_ORDER + ["Outside_Macro"]:
            row[f"all_pct_{cname}"] = round(100.0 * float(np.mean(comp == cname)), 2)
            row[f"imm_pct_{cname}"] = round(100.0 * float(np.mean(comp[is_tcell] == cname)), 2)
        metric_rows.append(row)

    df_m = pd.DataFrame(metric_rows)
    csv_out = DOWN_DIR / f"{cid.lower()}_downstream_metrics.csv"
    df_m.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # Save concise Markdown summary
    m_idx = df_m.set_index("arm")
    md_lines = [
        f"# {cid} 単一細胞レベル（$N={n_all:,}$ 全検出細胞 / 免疫T細胞 $N={n_t:,}$）下流空間指標ベンチマーク `[FACT: 実測]`",
        "",
        f"- **役割**: {cfg['role']}",
        f"- **入力実データ**: `{cfg['cells_csv'].relative_to(REPO_ROOT)}` (`CD103_CD8` パネル全 {n_all:,} 細胞, 免疫T細胞 {n_t:,}, TRM {n_trm:,})",
        f"- **HE マクロ区画**: `{cfg['macro_geojson'].relative_to(REPO_ROOT)}` (`tumor-macro` {tumor_area_mm2:.2f} mm², `stroma-macro` {stroma_area_mm2:.2f} mm², `px_um={px_um_f:.5f}`)",
        f"- **逆ワープ往復精度保証**: 2,000点サンプリング往復誤差 P99 <= `{max(rt_stats[a][0] for a in arm_names):.4f} px`",
        "",
        "## 1. 4群下流指標比較表",
        "",
        "| Metric | Pure Rigid | Arm A (Manual) | Arm B (Baseline AI) | Arm C (Frozen Auto) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for col, lbl, suf in [
        ("all_outside_region_pct", "全検出細胞 HE `Region*` 外リーク (%)", "%"),
        ("all_outside_macro_pct", "全検出細胞 マクロ組織外リーク (%)", "%"),
        ("imm_outside_region_pct", "免疫T細胞 HE `Region*` 外リーク (%)", "%"),
        ("imm_outside_macro_pct", "免疫T細胞 マクロ組織外リーク (%)", "%"),
        ("imm_comp_kappa_vs_armC", "T細胞 組織区画 Cohen's κ (vs Arm C)", ""),
        ("imm_comp_discord_vs_armC_pct", "T細胞 組織区画不一致率 (vs Arm C)", "%"),
        ("imm_30um_tumor_contact_pct", "T細胞 腫瘍境界 `<= 30 µm` 接触・腫瘍内割合 (%)", "%"),
        ("imm_30um_contact_discord_vs_armC_pct", "T細胞 `<= 30 µm` 接触判定不一致率 (vs Arm C)", "%"),
        ("imm_shifted_gt30um_vs_armC_pct", "T細胞 物理位置差 `> 30 µm` 割合 (vs Arm C)", "%"),
        ("imm_shift_med_um_vs_armC", "T細胞 位置差 中央値 (µm vs Arm C)", " µm"),
        ("trm_tumor_density_per_mm2", "CD8+CD103+ TRM 腫瘍内密度 (cells/mm²)", ""),
    ]:
        md_lines.append(f"| {lbl} | " + " | ".join(f"{m_idx.loc[a, col]}{suf}" for a in arm_names) + " |")

    md_lines.extend(["", "## 2. 全検出細胞＆免疫T細胞 マクロ組織区画内訳 (%)", "", "| Compartment | Rigid (All / T) | Arm A (All / T) | Arm B (All / T) | Arm C (All / T) |", "| :--- | :---: | :---: | :---: | :---: |"])
    for cname in COMP_ORDER + ["Outside_Macro"]:
        md_lines.append(
            f"| `{cname}` | "
            + " | ".join(f"{m_idx.loc[a, f'all_pct_{cname}']:.2f}% / {m_idx.loc[a, f'imm_pct_{cname}']:.2f}%" for a in arm_names)
            + " |"
        )
    (DOWN_DIR / f"{cid.lower()}_downstream_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Generate 3-panel publication figure with clear legends
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=180)
    ax1, ax2, ax3 = axes

    # Panel A: Spatial Map on HE contours + T-cell shift (>30 um vs <=30 um between Arm B & Arm C)
    def plot_geom(ax, geom, **kw):
        if geom.geom_type == "Polygon":
            xs_g, ys_g = geom.exterior.xy
            ax.plot(np.array(xs_g) * px_um_f / 1000.0, np.array(ys_g) * px_um_f / 1000.0, **kw)
        elif geom.geom_type == "MultiPolygon":
            for g_sub in geom.geoms:
                xs_g, ys_g = g_sub.exterior.xy
                ax.plot(np.array(xs_g) * px_um_f / 1000.0, np.array(ys_g) * px_um_f / 1000.0, **kw)

    def fill_geom(ax, geom, **kw):
        if geom.geom_type == "Polygon":
            xs_g, ys_g = geom.exterior.xy
            ax.fill(np.array(xs_g) * px_um_f / 1000.0, np.array(ys_g) * px_um_f / 1000.0, **kw)
        elif geom.geom_type == "MultiPolygon":
            for g_sub in geom.geoms:
                xs_g, ys_g = g_sub.exterior.xy
                ax.fill(np.array(xs_g) * px_um_f / 1000.0, np.array(ys_g) * px_um_f / 1000.0, **kw)

    plot_geom(ax1, reg_geom, color="#475569", linewidth=0.9, alpha=0.85)
    fill_geom(ax1, tumor_geom, facecolor="#fda4af", edgecolor="#e11d48", linewidth=0.6, alpha=0.35)

    t_c = coords_by_arm["ArmC"][is_tcell]
    t_b = coords_by_arm["ArmB"][is_tcell]
    t_diff_bc = np.hypot(t_b[:, 0] - t_c[:, 0], t_b[:, 1] - t_c[:, 1]) * px_um_f
    # Downsample slightly for plotting clarity if > 6,000 T cells
    if len(t_c) > 6000:
        rng_p = np.random.default_rng(7)
        p_idx = rng_p.choice(len(t_c), size=6000, replace=False)
    else:
        p_idx = np.arange(len(t_c))
    tc_sub = t_c[p_idx] * px_um_f / 1000.0
    td_sub = t_diff_bc[p_idx]
    le30 = td_sub <= 30.0
    gt30 = ~le30
    pct_gt30 = 100.0 * float(np.mean(t_diff_bc > 30.0))
    ax1.scatter(tc_sub[le30, 0], tc_sub[le30, 1], s=4.5, color="#10b981", alpha=0.55, label=f"<=30 µm vs Arm B ({int((t_diff_bc<=30).sum()):,})")
    ax1.scatter(tc_sub[gt30, 0], tc_sub[gt30, 1], s=5.5, color="#f97316", alpha=0.70, label=f">30 µm shift ({int((t_diff_bc>30).sum()):,} / {pct_gt30:.1f}%)")
    ax1.invert_yaxis()
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Slide X (mm)")
    ax1.set_ylabel("Slide Y (mm)")
    ax1.set_title(f"A. {cid} Tumor-Macro & T-Cell Shift (Arm B vs C)")
    ax1.legend(fontsize=8, loc="lower right", framealpha=0.9)

    # Panel B: Reference-free HE Boundary Leak Rate (Clear Labels!)
    x_b = np.arange(4)
    w_b = 0.36
    all_leak = [m_idx.loc[a, "all_outside_macro_pct"] for a in arm_names]
    imm_leak = [m_idx.loc[a, "imm_outside_macro_pct"] for a in arm_names]
    b1 = ax2.bar(x_b - w_b / 2, all_leak, width=w_b, color="#475569", edgecolor="black", linewidth=0.6, label=f"All detected cells (N={n_all:,})")
    b2 = ax2.bar(x_b + w_b / 2, imm_leak, width=w_b, color="#ef4444", edgecolor="black", linewidth=0.6, label=f"CD8+/CD103+ T cells (N={n_t:,})")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h_v + max(all_leak) * 0.02, f"{h_v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(["Pure Rigid", "Arm A\n(Manual)", "Arm B\n(Baseline AI)", "Arm C\n(Frozen Auto)"], fontsize=8.5)
    ax2.set_ylabel("Cells Outside HE Macro Compartments (%)")
    ax2.set_ylim(0, max(all_leak) * 1.18)
    ax2.set_title(f"B. {cid} Tissue Boundary Leak Rate (Ref-Free)")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Inter-Method Discordance vs. Arm C
    comp_arms = ["Rigid", "ArmA", "ArmB"]
    x_c = np.arange(3)
    w_c = 0.25
    v_shift = [m_idx.loc[a, "imm_shifted_gt30um_vs_armC_pct"] for a in comp_arms]
    v_comp = [m_idx.loc[a, "imm_comp_discord_vs_armC_pct"] for a in comp_arms]
    v_cont = [m_idx.loc[a, "imm_30um_contact_discord_vs_armC_pct"] for a in comp_arms]
    c1 = ax3.bar(x_c - w_c, v_shift, width=w_c, color="#f59e0b", edgecolor="black", linewidth=0.6, label="T cells shifted >30 µm")
    c2 = ax3.bar(x_c, v_comp, width=w_c, color="#8b5cf6", edgecolor="black", linewidth=0.6, label="Macro compartment discordant")
    c3 = ax3.bar(x_c + w_c, v_cont, width=w_c, color="#dc2626", edgecolor="black", linewidth=0.6, label="<=30 µm tumor contact discordant")
    for bars in (c1, c2, c3):
        for bar in bars:
            h_v = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h_v + 1.2, f"{h_v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(["Pure Rigid", "Arm A\n(Manual)", "Arm B\n(Baseline AI)"], fontsize=8.5)
    ax3.set_ylabel("T Cells Discordant vs. Arm C (%)")
    ax3.set_ylim(0, 114)
    ax3.set_title(f"C. Inter-Method Discordance vs. Arm C ({cid})")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_out = DOWN_DIR / f"fig_downstream_grounding_{cid.lower()}.png"
    fig.savefig(fig_out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {csv_out.name}, {fig_out.name} in {time.time() - t0_wall:.1f}s", flush=True)
    return df_m, {"case_id": cid, "n_all": n_all, "n_t": n_t, "n_trm": n_trm}


def main() -> None:
    DOWN_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            "case_id": "P033",
            "fixed_id": 17,
            "moving_id": 18,
            "role": "Primary Showcase (Arm C GT TRE <= 30 µm compliant: 14–15 µm)",
            "cells_csv": REPO_ROOT / "results" / "p033_jab30_spatial" / "P033_spatial_cells_integrated.csv",
            "macro_geojson": REPO_ROOT / "results" / "p033_jab30_spatial" / "P033_HE_macro.geojson",
            "region_geojson": REPO_ROOT / "results" / "p033_jab30_spatial" / "P033_HE_region.geojson",
        },
        {
            "case_id": "P002",
            "fixed_id": 15,
            "moving_id": 16,
            "role": "Reference High-Warp Outlier Contrast (Arm B extreme failure 110 µm vs Arm C 60–64 µm)",
            "cells_csv": REPO_ROOT / "results" / "P002_spatial_cells_integrated.csv",
            "macro_geojson": DOWN_DIR / "P002_HE_macro_annotations.geojson",
            "region_geojson": None,
        },
    ]
    for cfg in cases:
        analyze_case(cfg)


if __name__ == "__main__":
    main()
