#!/usr/bin/env python3
"""
ACROBAT Validation (100 cases, 200 pyramidal TIFFs) 向け Warpy Arm C (C1+C3+C5) 評価スクリプト。

- 既存エンジン `warpy_armc_engine.py` と `auto_warpy_landmarks.py` のロジックをそのまま再利用し、
  ACROBAT のピラミッド階層（Level 0 = 10X ~0.91 um/px, Level 2 = 4x ~3.64 um/px, Level 4 = 16x ~14.58 um/px）
  に物理解像度を合わせて実行する。
- `ihc_x, ihc_y` (Moving 10X px) を Rigid + Arm C TPS で `he_x, he_y` (Fixed 10X px) へ変換し、
  Grand Challenge 提出用 CSV とケース別 QC ログ・オーバーレイプレビューを出力する。
"""

import argparse
import gc
import math
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from auto_warpy_landmarks import (
    build_features,
    estimate_rigid_coarse_to_fine,
    mm_to_px16,
    read_ome_level,
)
from warpy_armc_engine import (
    build_c1_features,
    c5_strain_and_jacobian_prune,
    detect_orthogonal_lumens_4x,
    match_c1_hngf,
    select_c3_hybrid_landmarks,
)


def _ndpi_to_tiff_path(ndpi_name: str, images_dir: str) -> str:
    stem = os.path.splitext(ndpi_name)[0]
    return os.path.join(images_dir, f"{stem}.tiff")


def _mask_slide_border(rgb: np.ndarray, frac: float = 0.04) -> np.ndarray:
    """スライド端のカバーガラス縁・スキャナ黒枠を白埋めして Rigid/特徴抽出の誤吸着を防ぐ。"""
    out = rgb.copy()
    h, w = out.shape[:2]
    my = max(1, int(round(h * frac)))
    mx = max(1, int(round(w * frac)))
    out[:my, :] = 255
    out[-my:, :] = 255
    out[:, :mx] = 255
    out[:, -mx:] = 255
    return out


def _akaze_ransac_rigid_fallback(f_16: np.ndarray, m_16: np.ndarray, best_M: np.ndarray, best_ecc: float) -> tuple[np.ndarray, float]:
    """ECCが低い(<0.25)場合のみ、組織特徴マップ上でAKAZE+RANSAC(相似/剛体)を試し、ECCが改善すれば採用する。"""
    _, f_feat = build_features(f_16)
    _, m_feat = build_features(m_16)
    f_u8 = np.clip(f_feat * 255.0, 0, 255).astype(np.uint8)
    m_u8 = np.clip(m_feat * 255.0, 0, 255).astype(np.uint8)

    akaze = cv2.AKAZE_create(threshold=0.0005)
    kp_f, des_f = akaze.detectAndCompute(f_u8, None)
    kp_m, des_m = akaze.detectAndCompute(m_u8, None)
    if des_f is None or des_m is None or len(kp_f) < 10 or len(kp_m) < 10:
        return best_M, best_ecc

    if len(kp_f) > 15000:
        idx_f = np.argsort([k.response for k in kp_f])[::-1][:15000]
        kp_f = [kp_f[i] for i in idx_f]
        des_f = des_f[idx_f]
    if len(kp_m) > 15000:
        idx_m = np.argsort([k.response for k in kp_m])[::-1][:15000]
        kp_m = [kp_m[i] for i in idx_m]
        des_m = des_m[idx_m]

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_m, des_f, k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance] if matches else []
    if len(good) < 8:
        return best_M, best_ecc

    pts_m = np.float32([kp_m[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_f = np.float32([kp_f[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    cv2.setRNGSeed(42)
    M_est, inliers = cv2.estimateAffinePartial2D(pts_m, pts_f, method=cv2.RANSAC, ransacReprojThreshold=15.0, maxIters=3000)
    if M_est is None or inliers is None or int(inliers.sum()) < 6:
        return best_M, best_ecc

    # Reject 4-DOF similarity transform if scale drifted > 15%
    sx = math.hypot(M_est[0, 0], M_est[1, 0])
    if not (0.85 <= sx <= 1.15):
        return best_M, best_ecc

    hf, wf = f_16.shape[:2]
    # Compute Pearson correlation on tissue features (consistent with estimate_rigid_coarse_to_fine)
    _, m_feat_w = build_features(cv2.warpAffine(m_16, M_est, (wf, hf), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)))
    a = f_feat.ravel()[::4]
    b = m_feat_w.ravel()[::4]
    if np.std(a) > 1e-6 and np.std(b) > 1e-6:
        ecc_new = float(np.corrcoef(a, b)[0, 1])
    else:
        ecc_new = -1.0
    if np.isfinite(ecc_new) and ecc_new > best_ecc:
        print(f"  [AKAZE-RANSAC Rescue] inliers={int(inliers.sum())}/{len(good)} | ECC: {best_ecc:.4f} -> {ecc_new:.4f}")
        return M_est.astype(np.float64), ecc_new
    return best_M, best_ecc


def run_single_case(
    he_path: str,
    ihc_path: str,
    px_um_he: float,
    px_um_ihc: float,
    ihc_pts: np.ndarray,
    preview_path: str = "",
) -> tuple[np.ndarray, dict]:
    """1症例 (HE=Fixed, IHC=Moving) に対して Rigid + Arm C を実行し、変換後 (he_x, he_y) と QC メタを返す。"""
    t0 = time.time()

    # ACROBAT TIFF: lv0=10X (~0.91 um/px), lv2=4x (~3.64 um/px), lv4=16x (~14.58 um/px)
    f_64, _, (fw0, fh0) = read_ome_level(he_path, 4)
    m_64, _, (mw0, mh0) = read_ome_level(ihc_path, 4)
    f_16, s_f16, _ = read_ome_level(he_path, 2)
    m_16, s_m16, _ = read_ome_level(ihc_path, 2)

    f_64 = _mask_slide_border(f_64, 0.04)
    m_64 = _mask_slide_border(m_64, 0.04)
    f_16 = _mask_slide_border(f_16, 0.04)
    m_16 = _mask_slide_border(m_16, 0.04)

    M_m2f, ecc_corr = estimate_rigid_coarse_to_fine(f_64, m_64, f_16, m_16)
    if ecc_corr < 0.25:
        M_m2f, ecc_corr = _akaze_ransac_rigid_fallback(f_16, m_16, M_m2f, ecc_corr)
    hf16, wf16 = f_16.shape[:2]
    m_16_rigid = cv2.warpAffine(m_16, M_m2f, (wf16, hf16), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    f_mask16, f_feat16 = build_features(f_16)
    m_mask16_rig, _ = build_features(m_16_rigid)

    # Corner anchors in ~3.64 um/px (f_16) space
    px_mm_ref = px_um_he / 1000.0
    max_hw = max(fw0 * px_um_he, mw0 * px_um_ihc) / 2.0 / 1000.0
    max_hh = max(fh0 * px_um_he, mh0 * px_um_ihc) / 2.0 / 1000.0
    corners_mm = [
        (-max_hw, -max_hh),
        (max_hw - px_mm_ref, -max_hh),
        (max_hw - px_mm_ref, max_hh - px_mm_ref),
        (-max_hw, max_hh - px_mm_ref),
    ]
    c_f_px = [mm_to_px16(c, s_f16, fw0, fh0, px_um_he) for c in corners_mm]

    # C3: 10X (~0.91 um/px) lumen detection at lv0 (fallback to lv1 if huge slide >600MP)
    if (fw0 * fh0) > 600_000_000:
        f_4, s_f4, _ = read_ome_level(he_path, 1)
    else:
        f_4, s_f4, _ = read_ome_level(he_path, 0)
    try:
        lumens_acc, lumens_rej = detect_orthogonal_lumens_4x(f_4, f_mask16, s_f16, s_f4, px_um_he)
    except MemoryError:
        del f_4
        gc.collect()
        f_4, s_f4, _ = read_ome_level(he_path, 1)
        lumens_acc, lumens_rej = detect_orthogonal_lumens_4x(f_4, f_mask16, s_f16, s_f4, px_um_he)
    del f_4
    gc.collect()

    # C1: H-CLAHE + NGF
    f_c1_16 = build_c1_features(f_16, f_mask16)
    m_c1_16 = build_c1_features(m_16_rigid, m_mask16_rig)

    pts_c3, lbl_c3 = select_c3_hybrid_landmarks(
        f_mask16,
        f_feat16,
        lumens_acc,
        d_perim_um=850.0,
        d_tier1_um=500.0,
        d_tier2_um=750.0,
        px_um_f=px_um_he,
        s_f16=s_f16,
    )

    s1, t1, l1, mc1, c1_scores = match_c1_hngf(
        f_c1_16, m_c1_16, pts_c3, lbl_c3, patch_half=52, search_radius=48, min_score=0.22
    )

    # Transform IHC µm coordinates -> 10X px -> Rigid f_16 space
    pts_m16 = (ihc_pts / px_um_ihc) / s_m16
    ones = np.ones((len(pts_m16), 1), dtype=np.float64)
    pts_m16_rig = (M_m2f @ np.hstack([pts_m16, ones]).T).T

    if len(s1) < 6:
        he_pts = (pts_m16_rig * s_f16) * px_um_he
        meta = {
            "status": "rigid_fallback",
            "n_points": 0,
            "n_lumens": len(lumens_acc),
            "ecc_corr": round(float(ecc_corr), 4),
            "mean_ncc": 0.0,
            "fold_pct": 0.0,
            "min_det_j": 1.0,
            "pruned_jac": 0,
            "runtime_sec": round(time.time() - t0, 2),
        }
        return he_pts, meta

    tps1 = RBFInterpolator(np.array(c_f_px + s1), np.array(c_f_px + t1), kernel="thin_plate_spline", smoothing=50.0)
    priors = [tuple(p) for p in tps1(np.array(pts_c3))]

    s2, t2, l2, mc2, c2_scores = match_c1_hngf(
        f_c1_16, m_c1_16, pts_c3, lbl_c3, patch_half=32, search_radius=18, min_score=0.24, prior_targets=priors
    )
    if len(s2) < 6:
        s2, t2, l2, mc2, c2_scores = s1, t1, l1, mc1, c1_scores

    px_um_16 = px_um_he * s_f16
    s_fin, t_fin, l_fin, c_fin, jac_stats = c5_strain_and_jacobian_prune(
        s2, t2, l2, c2_scores, c_f_px, f_mask16, px_um_16
    )
    mean_score = float(np.mean(c_fin)) if c_fin else mc2

    # Map Moving (rigid) -> Fixed (f_16) via TPS
    all_f_px = np.vstack([c_f_px, s_fin])
    all_w_px = np.vstack([c_f_px, t_fin])
    tps_m2f = RBFInterpolator(all_w_px, all_f_px, kernel="thin_plate_spline")
    pts_f16 = tps_m2f(pts_m16_rig)
    he_pts = (pts_f16 * s_f16) * px_um_he

    if preview_path:
        os.makedirs(os.path.dirname(preview_path), exist_ok=True)
        tps_f2m = RBFInterpolator(all_f_px, all_w_px, kernel="thin_plate_spline")
        sub_y, sub_x = np.mgrid[0:hf16:4, 0:wf16:4]
        mapped = tps_f2m(np.column_stack([sub_x.ravel(), sub_y.ravel()]))
        map_x = cv2.resize(mapped[:, 0].reshape(sub_y.shape).astype(np.float32), (wf16, hf16), interpolation=cv2.INTER_LINEAR)
        map_y = cv2.resize(mapped[:, 1].reshape(sub_y.shape).astype(np.float32), (wf16, hf16), interpolation=cv2.INTER_LINEAR)
        m_16_tps = cv2.remap(m_16_rigid, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

        f_inv = 255 - cv2.cvtColor(f_16, cv2.COLOR_RGB2GRAY)
        m_rig_inv = 255 - cv2.cvtColor(m_16_rigid, cv2.COLOR_RGB2GRAY)
        m_tps_inv = 255 - cv2.cvtColor(m_16_tps, cv2.COLOR_RGB2GRAY)
        ov_rigid = np.stack([m_rig_inv, f_inv, m_rig_inv], axis=2)
        ov_tps = np.stack([m_tps_inv, f_inv, m_tps_inv], axis=2)

        # Resize side-by-side to max width 1800
        panel = np.hstack([ov_rigid, ov_tps])
        scale_vis = min(1.0, 1800.0 / panel.shape[1])
        if scale_vis < 1.0:
            panel = cv2.resize(panel, (0, 0), fx=scale_vis, fy=scale_vis, interpolation=cv2.INTER_AREA)
        cv2.imwrite(preview_path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    meta = {
        "status": "ok",
        "n_points": len(s_fin),
        "n_lumens": len(lumens_acc),
        "ecc_corr": round(float(ecc_corr), 4),
        "mean_ncc": round(mean_score, 4),
        "fold_pct": round(float(jac_stats["fold_pct"]), 4),
        "min_det_j": round(float(jac_stats["min_detj"]), 3),
        "pruned_jac": int(jac_stats.get("pruned_jac", 0)),
        "runtime_sec": round(time.time() - t0, 2),
    }
    return he_pts, meta


def main():
    parser = argparse.ArgumentParser(description="Run Warpy Arm C on ACROBAT Validation set.")
    parser.add_argument("--csv", default="data/acrobat_validation_points.csv")
    parser.add_argument("--images_dir", default="<PATH_TO_ACROBAT_IMAGES>")
    parser.add_argument("--out_dir", default="results/acrobat_armc")
    parser.add_argument("--limit", type=int, default=0, help="Run only first N cases (0 = all 100).")
    parser.add_argument("--cases", default="", help="Comma-separated anon_id list to run (e.g. '19,87,15').")
    parser.add_argument("--save_previews", action="store_true", help="Save Rigid vs Arm C overlay previews.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv, index_col=0)
    case_ids = list(df["anon_id"].unique())
    if args.cases:
        sel = [int(x.strip()) for x in args.cases.split(",") if x.strip()]
        case_ids = [c for c in case_ids if c in sel]
        df = df[df["anon_id"].isin(case_ids)].copy()
    elif args.limit > 0:
        case_ids = case_ids[: args.limit]
        df = df[df["anon_id"].isin(case_ids)].copy()

    sub_csv = os.path.join(args.out_dir, f"acrobat_val_armc_n{len(case_ids)}.csv")
    qc_csv = os.path.join(args.out_dir, f"acrobat_val_armc_qc_n{len(case_ids)}.csv")
    ckpt_sub = os.path.join(args.out_dir, "acrobat_val_armc_checkpoint.csv")
    ckpt_qc = os.path.join(args.out_dir, "acrobat_val_armc_qc_checkpoint.csv")

    use_ckpt = (args.limit == 0 and not args.cases)
    done_ids = set()
    qc_rows = []
    if use_ckpt and os.path.exists(ckpt_sub) and os.path.exists(ckpt_qc):
        df_ckpt = pd.read_csv(ckpt_sub, index_col=0)
        qc_df_ckpt = pd.read_csv(ckpt_qc)
        done_ids = set(qc_df_ckpt["anon_id"].tolist())
        qc_rows = qc_df_ckpt.to_dict("records")
        for cid in done_ids:
            m = df["anon_id"] == cid
            df.loc[m, ["he_x", "he_y"]] = df_ckpt.loc[m, ["he_x", "he_y"]].values
        print(f"[RESUME] Loaded {len(done_ids)} completed cases from checkpoint.")

    for idx, cid in enumerate(case_ids, 1):
        if cid in done_ids:
            continue
        sub_idx = df.index[df["anon_id"] == cid]
        sub = df.loc[sub_idx]
        he_name = str(sub["anon_filename_he"].iloc[0])
        ihc_name = str(sub["anon_filename_ihc"].iloc[0])
        stain = str(sub["ihc_antibody"].iloc[0])
        px_um_he = float(sub["mpp_he_10X"].iloc[0])
        px_um_ihc = float(sub["mpp_ihc_10X"].iloc[0])
        ihc_pts = sub[["ihc_x", "ihc_y"]].to_numpy(dtype=np.float64)

        he_path = _ndpi_to_tiff_path(he_name, args.images_dir)
        ihc_path = _ndpi_to_tiff_path(ihc_name, args.images_dir)
        prev_path = os.path.join(args.out_dir, "previews", f"{cid}_{stain}_armc.png") if args.save_previews else ""

        he_pts, meta = run_single_case(he_path, ihc_path, px_um_he, px_um_ihc, ihc_pts, preview_path=prev_path)
        df.loc[sub_idx, "he_x"] = he_pts[:, 0]
        df.loc[sub_idx, "he_y"] = he_pts[:, 1]

        meta_row = {"anon_id": cid, "stain": stain, "n_landmarks": len(sub_idx), **meta}
        qc_rows.append(meta_row)
        print(
            f"[{idx}/{len(case_ids)}] Case {cid} ({stain}, {len(sub_idx)} pts): "
            f"status={meta['status']} pts={meta['n_points']} ecc={meta['ecc_corr']:.3f} "
            f"ncc={meta['mean_ncc']:.3f} fold={meta['fold_pct']:.2f}% time={meta['runtime_sec']:.1f}s"
        )
        if use_ckpt:
            df.to_csv(ckpt_sub)
            pd.DataFrame(qc_rows).to_csv(ckpt_qc, index=False)

    df.to_csv(sub_csv)
    pd.DataFrame(qc_rows).to_csv(qc_csv, index=False)
    print(f"Saved submission CSV: {sub_csv}")
    print(f"Saved QC log CSV:     {qc_csv}")


if __name__ == "__main__":
    main()
