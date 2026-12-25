#!/usr/bin/env python3
r"""
Step A: Held-out Test 12症例における 3群 (Arm A / Arm B / Arm C) 客観自動評価スクリプト。

全3群について Warpy JSON (realTransform_0 -> ThinPlateSpline -> realTransform_2) を
全く同一の物理座標マッピング関数で評価し、3群全ランドマーク集合 (A ∪ B ∪ C) から
100 µm 以上離れた 8x 独立高構造コーナー点上で:
  1. 全有効評価点 Proxy TRE (µm) / P90 / P95 / median NCC
  2. 3群共通評価点集合 (A ∩ B ∩ C) 上での厳密ペア比較 Proxy TRE
  3. 組織マスク 8x IoU・組織内部全体 NCC
  4. 16x TPS Jacobian 折り返し率 (fold_pct, min_det_j, max_det_j)
  5. End-to-End 所要時間比較
を算出し、Friedman 検定 + Holm-Bonferroni 補正 Wilcoxon 符号順位検定 + 10,000回 Bootstrap 95% CI、
可視化サマリ図、4x 3群比較クロップ画像を出力する。
"""

import csv
import gc
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.interpolate import RBFInterpolator
from scipy.stats import friedmanchisquare, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
REG_DIR = REPO_ROOT / "registration"
for _p in (str(SCRIPT_DIR), str(REG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from auto_warpy_landmarks import build_features, read_ome_level
from warpy_armc_engine import _subpixel_peak, compute_tps_jacobian

DATA_DIR = Path("<PATH_TO_OME_TIFF_DIR>")
OUT_DIR = REPO_ROOT / "results" / "warpy_3arm_benchmark"

CASES_ORDER = [
    ("P026", 1, 2, "GBM"),
    ("P027", 3, 4, "GBM"),
    ("P028", 5, 6, "GBM"),
    ("P005", 7, 8, "GI_met"),
    ("P012", 9, 10, "GI_met"),
    ("P019", 11, 12, "GI_met"),
    ("P024", 13, 14, "GI_met"),
    ("P002", 15, 16, "Lung_met"),
    ("P033", 17, 18, "Lung_met"),
    ("P042", 19, 20, "Lung_met"),
    ("P050", 21, 22, "Lung_met"),
    ("P030", 23, 24, "Anaplastic_Meningioma"),
]

ARMS = [
    ("ArmA", OUT_DIR / "armA_transforms"),
    ("ArmB", OUT_DIR / "armB_transforms"),
    ("ArmC", OUT_DIR / "armC_transforms"),
]


def _find_tps_dict(obj) -> Optional[dict]:
    if isinstance(obj, dict):
        if "srcPts" in obj and "tgtPts" in obj:
            return obj
        for v in obj.values():
            r = _find_tps_dict(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_tps_dict(v)
            if r is not None:
                return r
    return None


def parse_warpy_json(json_path: Path) -> dict:
    """Warpy InvertibleRealTransformSequence JSON から T0, TPS, T2 を抽出する。"""
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    t0 = np.array(d["realTransform_0"]["affinetransform3d"], dtype=np.float64).reshape(3, 4)
    t2 = np.array(d["realTransform_2"]["affinetransform3d"], dtype=np.float64).reshape(3, 4)
    wt = _find_tps_dict(d["realTransform_1"])
    if wt is None:
        raise ValueError(f"Could not find srcPts/tgtPts in {json_path}")
    src_mm = np.column_stack([wt["srcPts"][0], wt["srcPts"][1]]).astype(np.float64)
    tgt_mm = np.column_stack([wt["tgtPts"][0], wt["tgtPts"][1]]).astype(np.float64)
    tps = RBFInterpolator(src_mm, tgt_mm, kernel="thin_plate_spline")
    return {"t0": t0, "t2": t2, "src_mm": src_mm, "tgt_mm": tgt_mm, "tps": tps}


def mm_to_lvl0_px(mm_pts: np.ndarray, t_aff: np.ndarray, forward: bool = True) -> np.ndarray:
    """3x4 AffineTransform3D を用いて mm <-> level0 px 変換を行う。"""
    A = t_aff[:2, :2]
    b = t_aff[:2, 3]
    if forward:
        return mm_pts @ A.T + b[None, :]
    A_inv = np.linalg.inv(A)
    return (mm_pts - b[None, :]) @ A_inv.T


def warp_points_fixed_to_moving_lvl(
    f_pts: np.ndarray, s_f: float, s_m: float, wobj: dict
) -> np.ndarray:
    """Fixed 指定スケール座標 (N,2) -> Moving 指定スケール座標 (N,2) を厳密変換する。"""
    f_lvl0 = f_pts * s_f
    A0 = wobj["t0"][:2, :2]
    b0 = wobj["t0"][:2, 3]
    f_mm = f_lvl0 @ A0.T + b0[None, :]
    m_mm = wobj["tps"](f_mm)
    A2 = wobj["t2"][:2, :2]
    b2 = wobj["t2"][:2, 3]
    m_lvl0 = m_mm @ A2.T + b2[None, :]
    return m_lvl0 / s_m


def build_independent_eval_pts_8x_union(
    f_feat8: np.ndarray,
    f_mask8: np.ndarray,
    s_f8: float,
    px_um_8: float,
    arm_objs: dict[str, dict],
    patch_half8: int = 36,
    search_r8: int = 28,
) -> list[tuple[float, float]]:
    """全3群 (A ∪ B ∪ C) の全ランドマークから >=100 µm 離れた 8x 独立高構造コーナー点を選定する。"""
    h8, w8 = f_feat8.shape
    erode_px = max(8, int(round(120.0 / px_um_8)))
    interior = cv2.erode(
        f_mask8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    ) > 0
    corners = cv2.goodFeaturesToTrack(
        f_feat8,
        maxCorners=160,
        qualityLevel=0.03,
        minDistance=max(25, int(round(220.0 / px_um_8))),
        mask=interior.astype(np.uint8),
        blockSize=11,
    )

    excl_list = []
    for wobj in arm_objs.values():
        if len(wobj["src_mm"]) > 4:
            f0 = mm_to_lvl0_px(wobj["src_mm"][4:], wobj["t0"], forward=False)
            excl_list.append(f0 / s_f8)
    excl8 = np.vstack(excl_list) if excl_list else np.zeros((0, 2), dtype=np.float64)
    min_excl_px = 100.0 / px_um_8
    margin = patch_half8 + search_r8 + 4

    eval_pts8: list[tuple[float, float]] = []
    if corners is not None:
        for c in corners:
            x, y = float(c[0, 0]), float(c[0, 1])
            if x < margin or y < margin or x > w8 - margin - 1 or y > h8 - margin - 1:
                continue
            if len(excl8) > 0 and np.min(np.hypot(excl8[:, 0] - x, excl8[:, 1] - y)) < min_excl_px:
                continue
            eval_pts8.append((x, y))
    return eval_pts8


def warp_moving_to_fixed_8x(
    m_8: np.ndarray,
    m_feat8: np.ndarray,
    m_mask8: np.ndarray,
    fh8: int,
    fw8: int,
    s_f8: float,
    s_m8: float,
    wobj: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub_y, sub_x = np.mgrid[0:fh8:4, 0:fw8:4]
    f_pts = np.column_stack([sub_x.ravel(), sub_y.ravel()]).astype(np.float64)
    m_pts = warp_points_fixed_to_moving_lvl(f_pts, s_f8, s_m8, wobj)
    map_x = cv2.resize(m_pts[:, 0].reshape(sub_y.shape).astype(np.float32), (fw8, fh8), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(m_pts[:, 1].reshape(sub_y.shape).astype(np.float32), (fw8, fh8), interpolation=cv2.INTER_LINEAR)

    w_rgb8 = cv2.remap(m_8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    w_feat8 = cv2.remap(m_feat8, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=0.0)
    w_mask8 = cv2.remap(m_mask8, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    return w_rgb8, w_feat8, w_mask8


def save_4x_3arm_comparison(
    case_id: str,
    f_4: np.ndarray,
    m_4: np.ndarray,
    s_f4: float,
    s_m4: float,
    s_f8: float,
    eval_pts8: list[tuple[float, float]],
    arm_objs: dict[str, dict],
    out_path: Path,
    crop_half: int = 180,
) -> None:
    if not eval_pts8:
        return
    r_8to4 = s_f8 / s_f4
    pts4 = sorted([(p[0] * r_8to4, p[1] * r_8to4) for p in eval_pts8], key=lambda p: (p[1], p[0]))
    picks = [pts4[0], pts4[len(pts4) // 3], pts4[(2 * len(pts4)) // 3], pts4[-1]]
    seen = set()
    uniq = [p for p in picks if not (p in seen or seen.add(p))]

    fh4, fw4 = f_4.shape[:2]
    rows_img = []
    for ex, ey in uniq:
        cx, cy = int(round(ex)), int(round(ey))
        x0, x1 = max(0, cx - crop_half), min(fw4, cx + crop_half)
        y0, y1 = max(0, cy - crop_half), min(fh4, cy + crop_half)
        f_crop = f_4[y0:y1, x0:x1]
        f_g = 255 - cv2.cvtColor(f_crop, cv2.COLOR_RGB2GRAY)

        gy, gx = np.mgrid[y0:y1:2, x0:x1:2]
        f_sub = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
        cols = [f_crop]
        for arm_name in ["ArmA", "ArmB", "ArmC"]:
            m_sub = warp_points_fixed_to_moving_lvl(f_sub, s_f4, s_m4, arm_objs[arm_name])
            mx = cv2.resize(m_sub[:, 0].reshape(gy.shape).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            my = cv2.resize(m_sub[:, 1].reshape(gy.shape).astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            wc = cv2.remap(m_4, mx, my, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
            mg = 255 - cv2.cvtColor(wc, cv2.COLOR_RGB2GRAY)
            cols.append(np.stack([mg, f_g, mg], axis=2))
        rows_img.append(np.hstack(cols))

    cv2.imwrite(str(out_path), cv2.cvtColor(np.vstack(rows_img), cv2.COLOR_RGB2BGR))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m_all = len(pvals)
    adj = [float("nan")] * m_all
    valid = [(i, float(p)) for i, p in enumerate(pvals) if p is not None and not math.isnan(float(p))]
    if not valid:
        return adj
    m = len(valid)
    indexed = sorted(valid, key=lambda x: x[1])
    prev = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_i] = val
        prev = val
    return adj


def bootstrap_median_diff_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if len(diff) == 0 or np.any(np.isnan(diff)):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    obs = float(np.median(diff))
    if groups is not None:
        g_arr = np.asarray(groups)
        uniq = np.unique(g_arr)
        clusters = [diff[g_arr == g] for g in uniq]
        n_c = len(clusters)
        if n_c == 0:
            return float("nan"), float("nan"), float("nan")
        meds = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_c, size=n_c)
            sample = np.concatenate([clusters[idx] for idx in pick])
            meds[b] = np.median(sample)
        return obs, float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))
    n = len(diff)
    idxs = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(diff[idxs], axis=1)
    return obs, float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def compute_true_warpy_jacobian(
    wobj: dict,
    f_mask16: np.ndarray,
    s_f16: float,
    s_m16: float,
    step: int = 8,
) -> dict:
    """Evaluate Jacobian determinant of the actual Warpy TPS (Fixed 16x -> Moving 16x) on mask16."""
    h16, w16 = f_mask16.shape
    gy, gx = np.mgrid[0:h16:step, 0:w16:step]
    pts = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    mapped = warp_points_fixed_to_moving_lvl(pts, s_f16, s_m16, wobj)
    mx = mapped[:, 0].reshape(gy.shape)
    my = mapped[:, 1].reshape(gy.shape)

    dmx_dy, dmx_dx = np.gradient(mx, step, step)
    dmy_dy, dmy_dx = np.gradient(my, step, step)
    det_j = dmx_dx * dmy_dy - dmx_dy * dmy_dx

    m_sub = f_mask16[0:h16:step, 0:w16:step] > 0
    vals = det_j[m_sub]
    if len(vals) == 0:
        return {"fold_pct": 0.0, "extreme_pct": 0.0, "min_detj": 1.0, "max_detj": 1.0}
    return {
        "fold_pct": float(100.0 * np.mean(vals <= 0.0)),
        "extreme_pct": float(100.0 * np.mean((vals < 0.5) | (vals > 2.0))),
        "min_detj": float(np.min(vals)),
        "max_detj": float(np.max(vals)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmp_dir = OUT_DIR / "compare_4x"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    # Load runtimes
    df_arm_a = pd.read_csv(OUT_DIR / "armA_manual_timing_template.csv").set_index("case_id")
    df_auto = pd.read_csv(OUT_DIR / "auto_run_summary.csv")
    rt_map = {}
    for cid in df_arm_a.index:
        rt_map[(cid, "ArmA")] = float(df_arm_a.loc[cid, "manual_time_sec"])
    for _, r in df_auto.iterrows():
        arm_lbl = "ArmB" if r["mode"] == "armb" else "ArmC"
        rt_map[(r["case_id"], arm_lbl)] = float(r["runtime_sec"])

    per_case_rows = []
    per_pt_rows = []
    vis_cases = {"P026", "P012", "P002", "P030"}

    for cid, fid, mid, tgrp in CASES_ORDER:
        print(f"\n=== Evaluating [{cid}] ({tgrp}) Fixed={fid} <-- Moving={mid} ===", flush=True)
        f_path = DATA_DIR / f"{cid}_HE.ome.tif"
        m_path = DATA_DIR / f"{cid}_CD103_CD8.ome.tif"
        with tifffile.TiffFile(f_path) as tif:
            px_um_f = float(re.search(r'PhysicalSizeX="([0-9.]+)"', tif.ome_metadata or "").group(1))
        with tifffile.TiffFile(m_path) as tif:
            px_um_m = float(re.search(r'PhysicalSizeX="([0-9.]+)"', tif.ome_metadata or "").group(1))

        arm_objs = {}
        for arm_name, arm_dir in ARMS:
            jp = arm_dir / f"transform_{mid}_{fid}.json"
            if not jp.exists():
                raise FileNotFoundError(f"Missing transform JSON: {jp}")
            arm_objs[arm_name] = parse_warpy_json(jp)

        f_4, s_f4, _ = read_ome_level(str(f_path), 1)
        m_4, s_m4, _ = read_ome_level(str(m_path), 1)
        fh4, fw4 = f_4.shape[:2]
        mh4, mw4 = m_4.shape[:2]
        f_8 = cv2.resize(f_4, (fw4 // 2, fh4 // 2), interpolation=cv2.INTER_AREA)
        m_8 = cv2.resize(m_4, (mw4 // 2, mh4 // 2), interpolation=cv2.INTER_AREA)
        s_f8 = s_f4 * (fw4 / float(f_8.shape[1]))
        s_m8 = s_m4 * (mw4 / float(m_8.shape[1]))
        px_um_8 = px_um_f * s_f8

        f_mask8, f_feat8 = build_features(f_8)
        m_mask8, m_feat8 = build_features(m_8)

        # Also get 16x mask/scale for Jacobian audit
        f_16, s_f16, _ = read_ome_level(str(f_path), 2)
        m_16, s_m16, _ = read_ome_level(str(m_path), 2)
        f_mask16, _ = build_features(f_16)
        del f_16, m_16

        patch_half8 = 36
        search_r8 = 28
        eval_pts8 = build_independent_eval_pts_8x_union(
            f_feat8, f_mask8, s_f8, px_um_8, arm_objs, patch_half8=patch_half8, search_r8=search_r8
        )
        print(f"  [Eval Grid 8x] union-excluded independent_pts={len(eval_pts8)} (px_um_8={px_um_8:.3f})", flush=True)

        if cid in vis_cases:
            save_4x_3arm_comparison(
                cid, f_4, m_4, s_f4, s_m4, s_f8, eval_pts8, arm_objs, cmp_dir / f"{cid}_4x_3arm.png"
            )
        del f_4, m_4
        gc.collect()

        # Evaluate each arm on the identical eval_pts8 grid
        fh8, fw8 = f_feat8.shape
        arm_pt_errs: dict[str, dict[int, float]] = {}
        arm_case_meta: dict[str, dict] = {}

        for arm_name, _ in ARMS:
            wobj = arm_objs[arm_name]
            _, w_feat8, w_mask8 = warp_moving_to_fixed_8x(m_8, m_feat8, m_mask8, fh8, fw8, s_f8, s_m8, wobj)
            inter = np.sum((f_mask8 > 0) & (w_mask8 > 0))
            union = np.sum((f_mask8 > 0) | (w_mask8 > 0))
            iou_8x = float(inter / max(union, 1))
            both = (f_mask8 > 0) | (w_mask8 > 0)
            interior_ncc = float(np.corrcoef(f_feat8[both][::4], w_feat8[both][::4])[0, 1]) if np.sum(both) > 200 else 0.0

            # True Jacobian on Fixed 16x -> Moving 16x space (using exact Warpy TPS)
            jac = compute_true_warpy_jacobian(wobj, f_mask16, s_f16, s_m16, step=8)

            pt_errs: dict[int, float] = {}
            nccs = []
            for pidx, (ex, ey) in enumerate(eval_pts8):
                ix, iy = int(round(ex)), int(round(ey))
                tx0, tx1 = ix - patch_half8, ix + patch_half8 + 1
                ty0, ty1 = iy - patch_half8, iy + patch_half8 + 1
                sx0, sx1 = max(0, tx0 - search_r8), min(fw8, tx1 + search_r8)
                sy0, sy1 = max(0, ty0 - search_r8), min(fh8, ty1 + search_r8)
                t = f_feat8[ty0:ty1, tx0:tx1]
                s = w_feat8[sy0:sy1, sx0:sx1]
                if np.std(t) < 0.02 or np.std(s) < 0.02:
                    continue
                res = cv2.matchTemplate(s, t, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv < 0.40:
                    continue
                dx_s, dy_s = _subpixel_peak(res, ml[0], ml[1])
                mx_e = sx0 + ml[0] + dx_s + patch_half8
                my_e = sy0 + ml[1] + dy_s + patch_half8
                err_um = math.hypot(mx_e - ex, my_e - ey) * px_um_8
                pt_errs[pidx] = err_um
                nccs.append(float(mv))
                per_pt_rows.append({
                    "case_id": cid,
                    "tumor_group": tgrp,
                    "arm": arm_name,
                    "pt_idx": pidx,
                    "x8": round(ex, 1),
                    "y8": round(ey, 1),
                    "err_um": round(err_um, 3),
                    "ncc_8x": round(float(mv), 4),
                })

            arm_pt_errs[arm_name] = pt_errs
            arm_case_meta[arm_name] = {
                "n_json_pts": len(wobj["src_mm"]),
                "n_eval_pts": len(pt_errs),
                "proxy_tre_med_um": round(float(np.median(list(pt_errs.values()))), 2) if pt_errs else -1.0,
                "proxy_tre_mean_um": round(float(np.mean(list(pt_errs.values()))), 2) if pt_errs else -1.0,
                "proxy_tre_p90_um": round(float(np.percentile(list(pt_errs.values()), 90)), 2) if pt_errs else -1.0,
                "proxy_tre_p95_um": round(float(np.percentile(list(pt_errs.values()), 95)), 2) if pt_errs else -1.0,
                "med_ncc_8x": round(float(np.median(nccs)), 4) if nccs else 0.0,
                "iou_8x": round(iou_8x, 4),
                "interior_ncc_8x": round(interior_ncc, 4),
                "fold_pct": round(float(jac["fold_pct"]), 4),
                "min_det_j": round(float(jac["min_detj"]), 3),
                "max_det_j": round(float(jac["max_detj"]), 3),
                "runtime_sec": round(rt_map[(cid, arm_name)], 2),
            }

        common_idxs = sorted(set(arm_pt_errs["ArmA"]) & set(arm_pt_errs["ArmB"]) & set(arm_pt_errs["ArmC"]))
        for arm_name, _ in ARMS:
            c_vals = [arm_pt_errs[arm_name][i] for i in common_idxs]
            meta = arm_case_meta[arm_name]
            row = {
                "case_id": cid,
                "tumor_group": tgrp,
                "arm": arm_name,
                **meta,
                "n_common_pts": len(common_idxs),
                "common_tre_med_um": round(float(np.median(c_vals)), 2) if c_vals else -1.0,
                "common_tre_mean_um": round(float(np.mean(c_vals)), 2) if c_vals else -1.0,
                "common_tre_p90_um": round(float(np.percentile(c_vals, 90)), 2) if c_vals else -1.0,
            }
            per_case_rows.append(row)
            print(
                f"  [{arm_name}] pts={meta['n_json_pts']:3d} | eval={meta['n_eval_pts']:2d} (common={len(common_idxs):2d}) | "
                f"CommonTRE med={row['common_tre_med_um']:5.2f} P90={row['common_tre_p90_um']:5.2f} µm | "
                f"IoU={meta['iou_8x']:.4f} Fold={meta['fold_pct']:.2f}% minJ={meta['min_det_j']:.2f} | t={meta['runtime_sec']:.1f}s",
                flush=True,
            )

        del f_8, m_8, f_mask8, f_feat8, m_mask8, m_feat8, f_mask16
        gc.collect()

    df_case = pd.DataFrame(per_case_rows)
    df_pt = pd.DataFrame(per_pt_rows)
    case_csv = OUT_DIR / "stepA_3arm_eval_per_case.csv"
    pt_csv = OUT_DIR / "stepA_3arm_eval_per_point.csv"
    df_case.to_csv(case_csv, index=False, encoding="utf-8-sig")
    df_pt.to_csv(pt_csv, index=False, encoding="utf-8-sig")

    # Statistical summary across N=12 cases
    valid_cids = df_case.groupby("case_id")["n_common_pts"].min()
    paired_cids = [c for c, _, _, _ in CASES_ORDER if valid_cids.get(c, 0) > 0]
    piv = df_case[df_case["case_id"].isin(paired_cids)].pivot(index="case_id", columns="arm")
    piv_all = df_case.pivot(index="case_id", columns="arm")

    lines = [
        "# Step A: Held-out Test 12症例 3群 (Arm A / B / C) 客観自動評価サマリ `[FACT: 実測]`",
        "",
        f"- 有効共通評価点ペア比較可能症例数: **{len(paired_cids)}/12**",
        f"- 評価グリッド設定: 8x 解像度、3群全ランドマーク (`A ∪ B ∪ C`) から `>= 100 µm` 除外、`search_r8 = 28 px (~100 µm)`、`NCC >= 0.40`",
        "",
        "## 1. 記述統計（全12例 & 共通評価点セット）",
        "",
        "| Metric | Arm A (Manual) | Arm B (Baseline Auto) | Arm C (Frozen Auto) |",
        "| :--- | :--- | :--- | :--- |",
    ]

    def fmt_med_iqr(s: pd.Series, dec: int = 2, filter_nonneg: bool = False) -> str:
        if filter_nonneg:
            s = s[s >= 0]
        return f"{s.median():.{dec}f} [{s.quantile(0.25):.{dec}f}–{s.quantile(0.75):.{dec}f}]"

    for col, lbl, dec, fnn in [
        ("common_tre_med_um", "Common Proxy TRE 中央値 [IQR] (µm)", 2, True),
        ("common_tre_p90_um", "Common Proxy TRE P90 [IQR] (µm)", 2, True),
        ("proxy_tre_med_um", "All-Valid Proxy TRE 中央値 [IQR] (µm, >=0有効例)", 2, True),
        ("iou_8x", "Tissue Mask 8x IoU [IQR]", 4, False),
        ("interior_ncc_8x", "Tissue Interior NCC [IQR]", 4, False),
        ("runtime_sec", "End-to-End Runtime [IQR] (s)", 1, False),
    ]:
        src_p = piv if "common" in col else piv_all
        lines.append(
            f"| {lbl} | {fmt_med_iqr(src_p[col]['ArmA'], dec, fnn)} | {fmt_med_iqr(src_p[col]['ArmB'], dec, fnn)} | {fmt_med_iqr(src_p[col]['ArmC'], dec, fnn)} |"
        )

    lines.extend(["", "## 2. ノンパラメトリック検定（Friedman + Holm補正 Wilcoxon + Bootstrap 95% CI）", ""])
    pairs = [("ArmC", "ArmB"), ("ArmC", "ArmA"), ("ArmB", "ArmA")]
    for metric, m_lbl, use_all in [
        ("common_tre_med_um", "Common Proxy TRE 中央値 (µm)", False),
        ("common_tre_p90_um", "Common Proxy TRE P90 (µm)", False),
        ("iou_8x", "Tissue Mask 8x IoU", True),
        ("runtime_sec", "End-to-End Runtime (s)", True),
    ]:
        src_p = piv_all if use_all else piv
        a = src_p[metric]["ArmA"].to_numpy()
        b = src_p[metric]["ArmB"].to_numpy()
        c = src_p[metric]["ArmC"].to_numpy()
        stat, p_fried = friedmanchisquare(a, b, c)
        p_raw = []
        diffs = []
        for x_n, y_n in pairs:
            xv, yv = src_p[metric][x_n].to_numpy(), src_p[metric][y_n].to_numpy()
            if np.allclose(xv, yv):
                p_raw.append(1.0)
            else:
                _, p_w = wilcoxon(xv, yv, alternative="two-sided")
                p_raw.append(float(p_w))
            diffs.append(bootstrap_median_diff_ci(xv, yv))
        p_adj = holm_bonferroni(p_raw)
        lines.append(f"### {m_lbl} ($N={len(a)}$)")
        lines.append(f"- Friedman test: $\\chi^2 = {stat:.3f}$, $p = {p_fried:.6f}$")
        for (x_n, y_n), pr, pa, (md, lo, hi) in zip(pairs, p_raw, p_adj, diffs):
            lines.append(f"  - **{x_n} - {y_n}**: median diff = `{md:+.3f}` (95% CI `[{lo:+.3f}, {hi:+.3f}]`), raw $p = {pr:.5f}$, Holm $p = {pa:.5f}$")
        lines.append("")

    md_path = OUT_DIR / "stepA_3arm_stats_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved stats summary: {md_path}")

    # Plot 2-panel comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    arm_labels = ["Arm A\n(Manual)", "Arm B\n(Baseline AI)", "Arm C\n(Frozen Auto)"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    # Panel 1: Paired Common Proxy TRE
    ax = axes[0]
    mat_tre = piv["common_tre_med_um"][["ArmA", "ArmB", "ArmC"]].to_numpy()
    for row in mat_tre:
        ax.plot([0, 1, 2], row, color="#BBBBBB", linewidth=1.0, alpha=0.7, zorder=1)
    bp = ax.boxplot([mat_tre[:, 0], mat_tre[:, 1], mat_tre[:, 2]], positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False, zorder=2)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for k in range(3):
        ax.scatter(np.full(len(mat_tre), k), mat_tre[:, k], color=colors[k], edgecolor="black", linewidth=0.5, s=36, zorder=3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(arm_labels)
    ax.set_ylabel("Independent 8x Proxy TRE Median (µm)")
    ax.set_title(f"Paired Proxy TRE (N={len(paired_cids)} cases)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: End-to-End Runtime (log scale)
    ax2 = axes[1]
    mat_rt = piv_all["runtime_sec"][["ArmA", "ArmB", "ArmC"]].to_numpy()
    for row in mat_rt:
        ax2.plot([0, 1, 2], row, color="#BBBBBB", linewidth=1.0, alpha=0.7, zorder=1)
    bp2 = ax2.boxplot([mat_rt[:, 0], mat_rt[:, 1], mat_rt[:, 2]], positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False, zorder=2)
    for patch, col in zip(bp2["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for k in range(3):
        ax2.scatter(np.full(len(mat_rt), k), mat_rt[:, k], color=colors[k], edgecolor="black", linewidth=0.5, s=36, zorder=3)
    ax2.set_yscale("log")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(arm_labels)
    ax2.set_ylabel("End-to-End Runtime (sec, log scale)")
    ax2.set_title("Operator + Compute Time (N=12 cases)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = OUT_DIR / "fig_stepA_3arm_summary.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
