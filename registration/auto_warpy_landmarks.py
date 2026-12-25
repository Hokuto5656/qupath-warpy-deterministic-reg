#!/usr/bin/env python3
"""
QuPath + Fiji/Warpy 用の自動初期位置合わせ・全周性＆内部ランドマーク生成スクリプト。

OME-TIFF のピラミッド階層（64x -> 16x）を安全に読み込み、
1. 自動 Rigid（全角探索 + 位相限定相関 + ECC 精密化）
2. Fixed(HE) 組織外周の全周性アンカー配置 + 内部構造コーナー点の配置
3. Moving(IHC) への 2段階 Coarse-to-Fine パッチマッチング + LOO TPS 外れ値除去
を行い、Warpy 完全互換の transform_<moving>_<fixed>.json と確認用プレビューPNGを出力する。
"""

import argparse
import json
import math
import os
import shutil
import time
from typing import Optional
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import tifffile
from scipy.interpolate import RBFInterpolator


def uri_to_local_path(uri: str) -> str:
    """file:/D:/... 形式の URI を Windows/POSIX のローカルパスに変換する。"""
    parsed = urlparse(uri)
    path = unquote(parsed.path)
    if os.name == "nt" and path.startswith("/") and len(path) > 2 and path[2] == ":":
        path = path[1:]
    return os.path.normpath(path)


def resolve_project_path(target: str) -> str:
    if os.path.isdir(target):
        cand = os.path.join(target, "project.qpproj")
        if os.path.exists(cand):
            return cand
    if os.path.isfile(target) and target.endswith(".qpproj"):
        return target
    raise FileNotFoundError(f"project.qpproj not found at: {target}")


def read_ome_level(path: str, level: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """OME-TIFF の指定ピラミッドレベル RGB 画像と level0 に対するスケール比を返す（破損タイル安全回避付き）。"""
    with tifffile.TiffFile(path) as tif:
        levels = tif.series[0].levels
        lv0 = levels[0]
        h0, w0 = int(lv0.shape[0]), int(lv0.shape[1])
        idx = min(level, len(levels) - 1)
        try:
            arr = levels[idx].asarray()
        except Exception:
            page = levels[idx].pages[0]
            fh = tif.filehandle
            im_h, im_w = int(page.shape[0]), int(page.shape[1])
            th, tw = int(page.tilelength), int(page.tilewidth)
            nt_x = (im_w + tw - 1) // tw
            nt_y = (im_h + th - 1) // th
            canvas = np.full((nt_y * th, nt_x * tw, 3), 255, dtype=np.uint8)
            bad = 0
            for tidx, (off, bc) in enumerate(zip(page.dataoffsets, page.databytecounts)):
                fh.seek(off)
                raw = fh.read(bc)
                try:
                    tile, _, _ = page.decode(raw, tidx)
                    ty, tx = divmod(tidx, nt_x)
                    canvas[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw] = tile[0, :, :, :3]
                except Exception:
                    bad += 1
            if bad > 0:
                print(f"  [SafeRead] {os.path.basename(path)} lv{idx}: recovered {bad} corrupted/empty tile(s) as white.")
            arr = canvas[:im_h, :im_w]

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        w = int(arr.shape[1])
    scale = w0 / float(w)
    return arr, scale, (w0, h0)


def build_features(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """組織マスク(0/255)と、背景0・組織構造強調済みの連続特徴マップ(float32)を生成。"""
    rgb_f = rgb.astype(np.float32)
    flat = rgb_f.reshape(-1, 3)
    bg_rgb = np.percentile(flat, 88, axis=0)
    color_diff = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=2)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg_gray = float(np.mean(bg_rgb))
    darkness = np.maximum(0.0, bg_gray - gray)
    tissue_score = np.maximum(color_diff * 0.7, darkness)

    u8_score = np.clip(tissue_score, 0, 255).astype(np.uint8)
    otsu_th, _ = cv2.threshold(u8_score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = max(12.0, min(otsu_th * 0.75, 45.0))
    _, mask = cv2.threshold(u8_score, th, 255, cv2.THRESH_BINARY)

    mask[0, :] = 0
    mask[-1, :] = 0
    mask[:, 0] = 0
    mask[:, -1] = 0

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = np.max(areas)
        clean = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= max(max_area * 0.02, 100):
                clean[labels == i] = 255
        mask = clean

    inv_gray = np.clip(bg_gray - gray, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    eq = clahe.apply(inv_gray).astype(np.float32) / 255.0
    mask_soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (7, 7), 1.5)
    feat = mask_soft * (0.35 + 0.65 * eq)
    feat = cv2.GaussianBlur(feat, (3, 3), 0.7)
    return mask, feat.astype(np.float32)


def estimate_rigid_coarse_to_fine(
    fixed_rgb_64: np.ndarray,
    moving_rgb_64: np.ndarray,
    fixed_rgb_16: np.ndarray,
    moving_rgb_16: np.ndarray,
) -> tuple[np.ndarray, float]:
    """64x -> 16x で全角探索＋位相相関＋ECC精密化を行い、Moving_16x -> Fixed_16x の 2x3 Rigid行列を返す。"""
    f_mask64, f_feat64 = build_features(fixed_rgb_64)
    m_mask64, m_feat64 = build_features(moving_rgb_64)
    hf64, wf64 = f_mask64.shape

    def centroid(m: np.ndarray) -> tuple[float, float]:
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            return m.shape[1] / 2.0, m.shape[0] / 2.0
        return float(np.mean(xs)), float(np.mean(ys))

    fcx, fcy = centroid(f_mask64)
    mcx, mcy = centroid(m_mask64)

    best_score = -1e9
    best_angle = 0.0
    best_M64 = np.eye(2, 3, dtype=np.float64)
    f_m_norm = (f_mask64 > 0).astype(np.float32)

    # 64x で 5度刻み探索 -> 上位候補周辺を 1度刻み精密探索
    candidates = []
    for angle in range(0, 360, 5):
        M = cv2.getRotationMatrix2D((mcx, mcy), angle, 1.0)
        M[0, 2] += fcx - mcx
        M[1, 2] += fcy - mcy
        warped_m = cv2.warpAffine(m_mask64, M, (wf64, hf64), flags=cv2.INTER_NEAREST)
        wm_bin = (warped_m > 0).astype(np.float32)
        shift, _ = cv2.phaseCorrelate(f_m_norm, wm_bin)
        dx, dy = float(shift[0]), float(shift[1])
        if abs(dx) > wf64 * 0.35 or abs(dy) > hf64 * 0.35:
            dx, dy = 0.0, 0.0

        M2 = M.copy()
        M2[0, 2] -= dx
        M2[1, 2] -= dy
        wm2 = cv2.warpAffine(wm_bin, M2, (wf64, hf64), flags=cv2.INTER_NEAREST)
        wf2 = cv2.warpAffine(m_feat64, M2, (wf64, hf64), flags=cv2.INTER_LINEAR)

        inter = np.sum((f_m_norm > 0.5) & (wm2 > 0.5))
        union = np.sum((f_m_norm > 0.5) | (wm2 > 0.5)) + 1e-6
        iou = inter / union
        valid = (f_m_norm > 0.5) | (wm2 > 0.5)
        if np.sum(valid) > 100:
            a, b = f_feat64[valid], wf2[valid]
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
        else:
            corr = 0.0
        score = iou * 1.5 + corr
        candidates.append((score, angle, M2))

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_angle, best_M64 = candidates[0]

    # 上位2候補の ±4度を 1度刻み＋重心/位相相関の両方で精密化
    for _, base_ang, _ in candidates[:2]:
        for d_ang in range(-4, 5):
            ang = (base_ang + d_ang) % 360
            M = cv2.getRotationMatrix2D((mcx, mcy), ang, 1.0)
            M[0, 2] += fcx - mcx
            M[1, 2] += fcy - mcy
            warped_m = cv2.warpAffine(m_mask64, M, (wf64, hf64), flags=cv2.INTER_NEAREST)
            wm_bin = (warped_m > 0).astype(np.float32)
            shift, _ = cv2.phaseCorrelate(f_m_norm, wm_bin)
            dx, dy = float(shift[0]), float(shift[1])
            trials = [M]
            if abs(dx) <= wf64 * 0.35 and abs(dy) <= hf64 * 0.35:
                M_pc = M.copy()
                M_pc[0, 2] -= dx
                M_pc[1, 2] -= dy
                trials.append(M_pc)
            for Mt in trials:
                wm2 = cv2.warpAffine(m_mask64, Mt, (wf64, hf64), flags=cv2.INTER_NEAREST) > 0
                wf2 = cv2.warpAffine(m_feat64, Mt, (wf64, hf64), flags=cv2.INTER_LINEAR)
                inter = np.sum((f_m_norm > 0.5) & wm2)
                union = np.sum((f_m_norm > 0.5) | wm2) + 1e-6
                iou = inter / union
                valid = (f_m_norm > 0.5) | wm2
                a, b = f_feat64[valid], wf2[valid]
                corr = float(np.corrcoef(a, b)[0, 1]) if np.sum(valid) > 100 and np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
                sc = iou * 1.5 + corr
                if sc > best_score:
                    best_score = sc
                    best_angle = ang
                    best_M64 = Mt

    # マルチスケール ECC (64x -> 32x -> 16x) で段階的に精密収束させる
    def run_ecc_step(f_im: np.ndarray, m_im: np.ndarray, M_init: np.ndarray, iters: int = 120) -> np.ndarray:
        hh, ww = f_im.shape
        warped_m = cv2.warpAffine(m_im, M_init.astype(np.float32), (ww, hh), flags=cv2.INTER_LINEAR)
        delta_mat = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
        try:
            _, delta_inv = cv2.findTransformECC(f_im, warped_m, delta_mat, cv2.MOTION_EUCLIDEAN, crit)
            M_3x3 = np.vstack([M_init.astype(np.float32), [0, 0, 1]])
            D_3x3 = np.vstack([delta_inv, [0, 0, 1]])
            M_ref = (np.linalg.inv(D_3x3) @ M_3x3)[:2, :]
            w0 = cv2.warpAffine(m_im, M_init.astype(np.float32), (ww, hh), flags=cv2.INTER_LINEAR)
            w1 = cv2.warpAffine(m_im, M_ref.astype(np.float32), (ww, hh), flags=cv2.INTER_LINEAR)
            c0 = float(np.corrcoef(f_im.ravel()[::4], w0.ravel()[::4])[0, 1])
            c1 = float(np.corrcoef(f_im.ravel()[::4], w1.ravel()[::4])[0, 1])
            return M_ref.astype(np.float64) if c1 > c0 else M_init
        except Exception:
            return M_init

    best_M64 = run_ecc_step(f_feat64, m_feat64, best_M64, iters=120)

    _, f_feat16 = build_features(fixed_rgb_16)
    _, m_feat16 = build_features(moving_rgb_16)
    hf16, wf16 = f_feat16.shape

    f_feat32 = cv2.resize(f_feat16, (wf16 // 2, hf16 // 2), interpolation=cv2.INTER_AREA)
    m_feat32 = cv2.resize(m_feat16, (m_feat16.shape[1] // 2, m_feat16.shape[0] // 2), interpolation=cv2.INTER_AREA)
    scale_64_to_32 = f_feat32.shape[1] / float(wf64)
    M32 = best_M64.copy()
    M32[0, 2] *= scale_64_to_32
    M32[1, 2] *= scale_64_to_32
    M32 = run_ecc_step(f_feat32, m_feat32, M32, iters=120)

    scale_32_to_16 = wf16 / float(f_feat32.shape[1])
    M16 = M32.copy()
    M16[0, 2] *= scale_32_to_16
    M16[1, 2] *= scale_32_to_16

    w_before = cv2.warpAffine(m_feat16, M16.astype(np.float32), (wf16, hf16), flags=cv2.INTER_LINEAR)
    c_before = float(np.corrcoef(f_feat16.ravel()[::4], w_before.ravel()[::4])[0, 1])
    M16_refined = run_ecc_step(f_feat16, m_feat16, M16, iters=150)
    w_after = cv2.warpAffine(m_feat16, M16_refined.astype(np.float32), (wf16, hf16), flags=cv2.INTER_LINEAR)
    c_after = float(np.corrcoef(f_feat16.ravel()[::4], w_after.ravel()[::4])[0, 1])
    best_c = max(c_before, c_after)

    # カバースリップ影等で全角探索が大外れした場合 (corr < 0.45)、±15度範囲＋画像中心合わせでリカバリ
    if best_c < 0.45:
        print(f"  [Rigid Fallback] Low ECC ({best_c:.4f}) at angle={best_angle}, retrying local [-15..15] deg...")
        best_loc_sc = -1e9
        best_loc_M64 = np.eye(2, 3, dtype=np.float64)
        for d_ang in range(-15, 16, 2):
            ang = d_ang % 360
            M = cv2.getRotationMatrix2D((wf64 / 2.0, hf64 / 2.0), ang, 1.0)
            wf2 = cv2.warpAffine(m_feat64, M, (wf64, hf64), flags=cv2.INTER_LINEAR)
            sc = float(np.corrcoef(f_feat64.ravel()[::2], wf2.ravel()[::2])[0, 1])
            if sc > best_loc_sc:
                best_loc_sc = sc
                best_loc_M64 = M
        best_loc_M64 = run_ecc_step(f_feat64, m_feat64, best_loc_M64, iters=150)
        M32_fb = best_loc_M64.copy()
        M32_fb[0, 2] *= scale_64_to_32
        M32_fb[1, 2] *= scale_64_to_32
        M32_fb = run_ecc_step(f_feat32, m_feat32, M32_fb, iters=150)
        M16_fb = M32_fb.copy()
        M16_fb[0, 2] *= scale_32_to_16
        M16_fb[1, 2] *= scale_32_to_16
        M16_fb_ref = run_ecc_step(f_feat16, m_feat16, M16_fb, iters=150)
        w_fb = cv2.warpAffine(m_feat16, M16_fb_ref.astype(np.float32), (wf16, hf16), flags=cv2.INTER_LINEAR)
        c_fb = float(np.corrcoef(f_feat16.ravel()[::4], w_fb.ravel()[::4])[0, 1])
        print(f"  [Rigid Fallback] local ECC corr: {c_fb:.4f}")
        if c_fb > best_c:
            return M16_fb_ref, c_fb

    print(f"  [Rigid 16x] best_coarse_angle={best_angle} deg | ECC corr: {c_before:.4f} -> {c_after:.4f}")
    return M16_refined, best_c


def select_fixed_landmarks(
    f_mask: np.ndarray,
    f_feat: np.ndarray,
    n_perim: int = 60,
    n_internal: int = 45,
    min_spacing_px: float = 70.0,
    edge_tight: bool = False,
) -> tuple[list[tuple[float, float]], list[str]]:
    """全周性ドット（組織輪郭の少し内側）と内部の象徴的構造コーナーを最小間隔ガード付きで選定する。"""
    h, w = f_mask.shape
    # 脂肪織などの疎な内部穴を埋めて、純粋な外側輪郭だけを取得する
    k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    solid_mask = cv2.morphologyEx(f_mask, cv2.MORPH_CLOSE, k_solid)
    contours, _ = cv2.findContours(solid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], []
    filled_mask = np.zeros_like(f_mask)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=-1)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    max_area = cv2.contourArea(contours[0])
    major_cnts = [c for c in contours if cv2.contourArea(c) >= max_area * 0.08]
    total_len = sum(cv2.arcLength(c, True) for c in major_cnts)

    dist_map = cv2.distanceTransform(filled_mask, cv2.DIST_L2, 5)
    perim_pts: list[tuple[float, float]] = []
    min_perim_dist_sq = (min_spacing_px * 0.75) ** 2

    for c in major_cnts:
        clen = cv2.arcLength(c, True)
        k = max(6, int(round(n_perim * (clen / total_len))))
        pts = c[:, 0, :]
        idxs = np.linspace(0, len(pts) - 1, k, endpoint=False, dtype=int)
        for idx in idxs:
            x, y = float(pts[idx, 0]), float(pts[idx, 1])
            win = 14
            x0, x1 = max(0, int(x) - win), min(w, int(x) + win + 1)
            y0, y1 = max(0, int(y) - win), min(h, int(y) + win + 1)
            sub_d = dist_map[y0:y1, x0:x1]
            d_min, d_max, d_tgt = (2.0, 6.0, 3.5) if edge_tight else (4.0, 14.0, 7.0)
            valid = (sub_d >= d_min) & (sub_d <= d_max)
            if np.any(valid):
                sub_lap = np.abs(cv2.Laplacian(f_feat[y0:y1, x0:x1], cv2.CV_32F))
                score = np.where(valid, sub_lap * 10.0 - np.abs(sub_d - d_tgt), -1e9)
                bi = np.unravel_index(np.argmax(score), score.shape)
                cand_x, cand_y = float(x0 + bi[1]), float(y0 + bi[0])
            else:
                cand_x, cand_y = x, y

            if all((cand_x - px) ** 2 + (cand_y - py) ** 2 >= min_perim_dist_sq for px, py in perim_pts):
                perim_pts.append((cand_x, cand_y))

    internal_mask = ((dist_map >= 16.0) & (f_mask > 0)).astype(np.uint8)
    adaptive_dist = max(min_spacing_px, math.sqrt(np.sum(f_mask > 0) / float(n_internal + 1)) * 0.72)
    corners = cv2.goodFeaturesToTrack(
        f_feat,
        maxCorners=n_internal * 5,
        qualityLevel=0.03,
        minDistance=adaptive_dist,
        mask=internal_mask,
        blockSize=9,
    )
    internal_pts: list[tuple[float, float]] = []
    min_int_perim_sq = (min_spacing_px * 0.8) ** 2
    if corners is not None:
        for c in corners:
            if len(internal_pts) >= n_internal:
                break
            cx, cy = float(c[0, 0]), float(c[0, 1])
            if all((cx - px) ** 2 + (cy - py) ** 2 >= min_int_perim_sq for px, py in perim_pts):
                internal_pts.append((cx, cy))

    labels = ["perim"] * len(perim_pts) + ["internal"] * len(internal_pts)
    print(f"  [Landmarks] selected {len(perim_pts)} perimeter + {len(internal_pts)} internal pts (min_spacing={min_spacing_px:.0f}px)")
    return perim_pts + internal_pts, labels


def ncc_match_points(
    f_feat: np.ndarray,
    m_feat: np.ndarray,
    pts_f: list[tuple[float, float]],
    labels: list[str],
    patch_half: int,
    search_radius: int,
    min_ncc: float,
    prior_targets: Optional[list[tuple[float, float]]] = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], float]:
    h_f, w_f = f_feat.shape
    h_m, w_m = m_feat.shape
    raw_src, raw_tgt, raw_lbl, confs = [], [], [], []

    for i, (fx, fy) in enumerate(pts_f):
        ix, iy = int(round(fx)), int(round(fy))
        tx0, tx1 = ix - patch_half, ix + patch_half + 1
        ty0, ty1 = iy - patch_half, iy + patch_half + 1
        if tx0 < 0 or ty0 < 0 or tx1 > w_f or ty1 > h_f:
            continue

        px_c, py_c = prior_targets[i] if prior_targets is not None else (fx, fy)
        ix_m, iy_m = int(round(px_c)), int(round(py_c))
        sx0 = max(0, ix_m - patch_half - search_radius)
        sx1 = min(w_m, ix_m + patch_half + 1 + search_radius)
        sy0 = max(0, iy_m - patch_half - search_radius)
        sy1 = min(h_m, iy_m + patch_half + 1 + search_radius)
        if (sx1 - sx0) <= (tx1 - tx0) + 2 or (sy1 - sy0) <= (ty1 - ty0) + 2:
            continue

        tmpl = f_feat[ty0:ty1, tx0:tx1]
        search_img = m_feat[sy0:sy1, sx0:sx1]
        if np.std(tmpl) < 0.02 or np.std(search_img) < 0.02:
            continue

        res = cv2.matchTemplate(search_img, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < min_ncc:
            continue

        mx_i, my_i = max_loc
        dx_sub, dy_sub = 0.0, 0.0
        rh, rw = res.shape
        if 0 < mx_i < rw - 1:
            vl, vc, vr = res[my_i, mx_i - 1], res[my_i, mx_i], res[my_i, mx_i + 1]
            d = 2.0 * (vl - 2.0 * vc + vr)
            if abs(d) > 1e-6:
                dx_sub = float(np.clip((vl - vr) / d, -0.5, 0.5))
        if 0 < my_i < rh - 1:
            vu, vc, vd = res[my_i - 1, mx_i], res[my_i, mx_i], res[my_i + 1, mx_i]
            d = 2.0 * (vu - 2.0 * vc + vd)
            if abs(d) > 1e-6:
                dy_sub = float(np.clip((vu - vd) / d, -0.5, 0.5))

        matched_x = sx0 + mx_i + dx_sub + patch_half
        matched_y = sy0 + my_i + dy_sub + patch_half
        raw_src.append((fx, fy))
        raw_tgt.append((matched_x, matched_y))
        raw_lbl.append(labels[i])
        confs.append(float(max_val))

    if len(raw_src) < 8:
        mean_c = float(np.mean(confs)) if confs else 0.0
        return raw_src, raw_tgt, raw_lbl, mean_c

    src_arr = np.array(raw_src, dtype=np.float64)
    tgt_arr = np.array(raw_tgt, dtype=np.float64)
    keep = np.ones(len(src_arr), dtype=bool)
    for _ in range(8):
        idx = np.where(keep)[0]
        if len(idx) < 8:
            break
        s_cur = src_arr[idx]
        d_cur = tgt_arr[idx] - s_cur
        residuals = []
        for k in range(len(idx)):
            tm = np.ones(len(idx), dtype=bool)
            tm[k] = False
            rbf = RBFInterpolator(s_cur[tm], d_cur[tm], kernel="thin_plate_spline", smoothing=800.0)
            pred = rbf(s_cur[k : k + 1])[0]
            residuals.append(np.linalg.norm(pred - d_cur[k]))
        residuals = np.array(residuals)
        med = np.median(residuals)
        worst_i = int(np.argmax(residuals))
        if residuals[worst_i] > max(12.0, med * 3.2):
            keep[idx[worst_i]] = False
        else:
            break

    kept_idx = np.where(keep)[0]
    clean_src = [tuple(p) for p in src_arr[keep]]
    clean_tgt = [tuple(p) for p in tgt_arr[keep]]
    clean_lbl = [raw_lbl[i] for i in kept_idx]
    mean_c = float(np.mean([confs[i] for i in kept_idx])) if len(kept_idx) else 0.0
    n_p = sum(1 for l in clean_lbl if l == "perim")
    n_i = sum(1 for l in clean_lbl if l == "internal")
    print(f"  [NCC p={patch_half}, r={search_radius}] kept {len(clean_src)}/{len(pts_f)} (perim={n_p}, int={n_i}), mean NCC={mean_c:.3f}")
    return clean_src, clean_tgt, clean_lbl, mean_c


def px16_to_mm(pt16: tuple[float, float], scale16: float, w0: int, h0: int, px_um: float) -> tuple[float, float]:
    return (pt16[0] * scale16 - w0 / 2.0) * (px_um / 1000.0), (pt16[1] * scale16 - h0 / 2.0) * (px_um / 1000.0)


def mm_to_px16(pt_mm: tuple[float, float], scale16: float, w0: int, h0: int, px_um: float) -> tuple[float, float]:
    return (pt_mm[0] / (px_um / 1000.0) + w0 / 2.0) / scale16, (pt_mm[1] / (px_um / 1000.0) + h0 / 2.0) / scale16


def extract_rigid_from_warpy_json(
    tf_path: str, s_f16: float, fw0: int, fh0: int, px_um_f: float, s_m16: float, mw0: int, mh0: int, px_um_m: float
) -> Optional[np.ndarray]:
    """既存の transform_*.json (4隅TPS) から Moving_16x -> Fixed_16x の 2x3 アフィン行列を抽出する。"""
    if not os.path.exists(tf_path):
        return None
    with open(tf_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    wt = d.get("realTransform_1", {}).get("wrappedTransform", {}).get("wrappedTransform", {})
    if "srcPts" in wt and len(wt["srcPts"][0]) >= 3:
        sx, sy = wt["srcPts"][0][:3], wt["srcPts"][1][:3]
        tx, ty = wt["tgtPts"][0][:3], wt["tgtPts"][1][:3]
        f_pts = np.array([mm_to_px16((x, y), s_f16, fw0, fh0, px_um_f) for x, y in zip(sx, sy)], dtype=np.float32)
        m_pts = np.array([mm_to_px16((x, y), s_m16, mw0, mh0, px_um_m) for x, y in zip(tx, ty)], dtype=np.float32)
        return cv2.getAffineTransform(m_pts, f_pts).astype(np.float64)
    return None


def build_warpy_json(
    fw0: int,
    fh0: int,
    px_um_f: float,
    mw0: int,
    mh0: int,
    px_um_m: float,
    src_mm: list[tuple[float, float]],
    tgt_mm: list[tuple[float, float]],
) -> dict:
    """Warpy 完全互換の InvertibleRealTransformSequence JSON 辞書を構築する。"""
    px_mm_f = px_um_f / 1000.0
    px_mm_m = px_um_m / 1000.0
    return {
        "type": "InvertibleRealTransformSequence",
        "size": 3,
        "realTransform_0": {
            "type": "AffineTransform3D",
            "affinetransform3d": [
                px_mm_f, 0.0, 0.0, -fw0 * px_mm_f / 2.0,
                0.0, px_mm_f, 0.0, -fh0 * px_mm_f / 2.0,
                0.0, 0.0, 0.001, -5.0e-4,
            ],
        },
        "realTransform_1": {
            "type": "InvertibleWrapped2DTransformAs3D",
            "wrappedTransform": {
                "type": "WrappedIterativeInvertibleRealTransform",
                "wrappedTransform": {
                    "type": "ThinplateSplineTransform",
                    "srcPts": [[float(p[0]) for p in src_mm], [float(p[1]) for p in src_mm]],
                    "tgtPts": [[float(p[0]) for p in tgt_mm], [float(p[1]) for p in tgt_mm]],
                },
            },
        },
        "realTransform_2": {
            "type": "AffineTransform3D",
            "affinetransform3d": [
                1.0 / px_mm_m, 0.0, 0.0, mw0 / 2.0,
                0.0, 1.0 / px_mm_m, 0.0, mh0 / 2.0,
                0.0, 0.0, 1000.0, 0.5,
            ],
        },
    }


def process_pair(
    proj_dir: str,
    fixed_entry: dict,
    moving_entry: dict,
    preview_dir: str,
    n_perim: int = 60,
    n_internal: int = 45,
    min_spacing_um: float = 500.0,
    skip_ge_pts: int = 6,
    use_existing_rigid: bool = False,
    pass1_radius: int = 48,
    edge_tight: bool = False,
    force: bool = False,
    dry_run: bool = False,
    mode: str = "armb",
    out_json_dir: str = "",
) -> dict:
    fid = int(fixed_entry["entryID"])
    mid = int(moving_entry["entryID"])
    fname = fixed_entry["imageName"]
    mname = moving_entry["imageName"]
    case_id = mname.split(" ")[0].split("_")[0]

    proj_tf_path = os.path.join(proj_dir, "data", str(mid), f"transform_{mid}_{fid}.json")
    if out_json_dir:
        os.makedirs(out_json_dir, exist_ok=True)
        tf_path = os.path.join(out_json_dir, f"transform_{mid}_{fid}.json")
    else:
        os.makedirs(os.path.dirname(proj_tf_path), exist_ok=True)
        tf_path = proj_tf_path

    if os.path.exists(tf_path) and not force:
        with open(tf_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        wt = existing.get("realTransform_1", {}).get("wrappedTransform", {}).get("wrappedTransform", {})
        n_existing = len(wt.get("srcPts", [[]])[0]) if "srcPts" in wt else 0
        if n_existing >= skip_ge_pts:
            print(f"[SKIP] {mname} ({mid}->{fid}): already has {n_existing} pts (>= {skip_ge_pts}).")
            return {
                "case_id": case_id,
                "fixed_id": fid,
                "moving_id": mid,
                "moving_name": mname,
                "mode": mode,
                "status": "skipped_done",
                "points": n_existing,
                "n_perim": 0,
                "n_tier1_lumen": 0,
                "n_tier2_or_int": 0,
                "ecc_corr": 0.0,
                "mean_ncc": 0.0,
                "fold_pct": 0.0,
                "min_det_j": 1.0,
                "max_det_j": 1.0,
                "jac_pruned": 0,
                "runtime_sec": 0.0,
                "preview_path": "",
            }

    fixed_path = uri_to_local_path(fixed_entry["serverBuilder"]["uri"])
    moving_path = uri_to_local_path(moving_entry["serverBuilder"]["uri"])
    px_um_f = float(fixed_entry["serverBuilder"]["metadata"]["pixelCalibration"]["pixelWidth"]["value"])
    px_um_m = float(moving_entry["serverBuilder"]["metadata"]["pixelCalibration"]["pixelWidth"]["value"])

    t0 = time.time()
    print(f"[RUN:{mode.upper()}] Fixed=[{fid}] {fname}  <--  Moving=[{mid}] {mname}")
    f_64, _, (fw0, fh0) = read_ome_level(fixed_path, 3)
    m_64, _, (mw0, mh0) = read_ome_level(moving_path, 3)
    f_16, s_f16, _ = read_ome_level(fixed_path, 2)
    m_16, s_m16, _ = read_ome_level(moving_path, 2)

    M_existing = None
    if use_existing_rigid:
        rigid_src = proj_tf_path if os.path.exists(proj_tf_path) else tf_path
        M_existing = extract_rigid_from_warpy_json(rigid_src, s_f16, fw0, fh0, px_um_f, s_m16, mw0, mh0, px_um_m)

    if M_existing is not None:
        M_m2f = M_existing
        ecc_corr = 1.0
        print(f"  [Rigid] Using existing manual Rigid from {os.path.basename(tf_path)}")
    else:
        M_m2f, ecc_corr = estimate_rigid_coarse_to_fine(f_64, m_64, f_16, m_16)
    M_f2m = cv2.invertAffineTransform(M_m2f)

    hf16, wf16 = f_16.shape[:2]
    m_16_rigid = cv2.warpAffine(m_16, M_m2f, (wf16, hf16), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    f_mask16, f_feat16 = build_features(f_16)
    m_mask16_rig, m_feat16_rigid = build_features(m_16_rigid)

    px_mm_ref = px_um_f / 1000.0
    max_hw = max(fw0 * px_um_f, mw0 * px_um_m) / 2.0 / 1000.0
    max_hh = max(fh0 * px_um_f, mh0 * px_um_m) / 2.0 / 1000.0
    corners_mm = [
        (-max_hw, -max_hh),
        (max_hw - px_mm_ref, -max_hh),
        (max_hw - px_mm_ref, max_hh - px_mm_ref),
        (-max_hw, max_hh - px_mm_ref),
    ]
    c_f_px = [mm_to_px16(c, s_f16, fw0, fh0, px_um_f) for c in corners_mm]

    from warpy_armc_engine import compute_tps_jacobian, run_armc_landmarks

    if mode == "armc":
        src_pts16, tgt_warped_pts16, final_lbl, mean_ncc, armc_meta = run_armc_landmarks(
            fixed_path=fixed_path,
            f_16=f_16,
            m_16_rigid=m_16_rigid,
            f_mask16=f_mask16,
            f_feat16=f_feat16,
            m_mask16_rig=m_mask16_rig,
            c_f_px=c_f_px,
            s_f16=s_f16,
            px_um_f=px_um_f,
            pass1_radius=pass1_radius,
        )
        if len(src_pts16) < 6:
            print(f"  [WARN] Too few Arm C matches ({len(src_pts16)}). Aborting write for safety.")
            return {
                "case_id": case_id,
                "fixed_id": fid,
                "moving_id": mid,
                "moving_name": mname,
                "mode": mode,
                "status": "failed_few_matches",
                "points": len(src_pts16),
                "n_perim": 0,
                "n_tier1_lumen": 0,
                "n_tier2_or_int": 0,
                "ecc_corr": round(float(ecc_corr), 4),
                "mean_ncc": 0.0,
                "fold_pct": 0.0,
                "min_det_j": 1.0,
                "max_det_j": 1.0,
                "jac_pruned": 0,
                "runtime_sec": round(time.time() - t0, 2),
                "preview_path": "",
            }
        n_perim_cnt = armc_meta["n_perim"]
        n_t1_cnt = armc_meta["n_tier1_lumen"]
        n_t2_cnt = armc_meta["n_tier2_corner"]
        jac_pruned = armc_meta["pruned_jac"]
        fold_pct = armc_meta["fold_pct"]
        min_det_j = armc_meta["min_det_j"]
        max_det_j = armc_meta["max_det_j"]
    else:
        min_spacing_px = min_spacing_um / (px_um_f * s_f16)
        fixed_pts16, labels = select_fixed_landmarks(
            f_mask16, f_feat16, n_perim=n_perim, n_internal=n_internal, min_spacing_px=min_spacing_px, edge_tight=edge_tight
        )

        # Pass 1: 大域的な非線形ズレ捕獲
        s1, t1, l1, _ = ncc_match_points(f_feat16, m_feat16_rigid, fixed_pts16, labels, patch_half=52, search_radius=pass1_radius, min_ncc=0.25)
        if len(s1) < 6:
            print(f"  [WARN] Too few Pass 1 matches ({len(s1)}). Aborting write for safety.")
            return {
                "case_id": case_id,
                "fixed_id": fid,
                "moving_id": mid,
                "moving_name": mname,
                "mode": mode,
                "status": "failed_few_matches",
                "points": len(s1),
                "n_perim": 0,
                "n_tier1_lumen": 0,
                "n_tier2_or_int": 0,
                "ecc_corr": round(float(ecc_corr), 4),
                "mean_ncc": 0.0,
                "fold_pct": 0.0,
                "min_det_j": 1.0,
                "max_det_j": 1.0,
                "jac_pruned": 0,
                "runtime_sec": round(time.time() - t0, 2),
                "preview_path": "",
            }

        tps_pass1 = RBFInterpolator(np.array(c_f_px + s1), np.array(c_f_px + t1), kernel="thin_plate_spline", smoothing=50.0)
        priors = [tuple(p) for p in tps_pass1(np.array(fixed_pts16))]

        # Pass 2: 局所精密マッチング
        src_pts16, tgt_warped_pts16, final_lbl, mean_ncc = ncc_match_points(
            f_feat16, m_feat16_rigid, fixed_pts16, labels, patch_half=32, search_radius=18, min_ncc=0.26, prior_targets=priors
        )
        if len(src_pts16) < 6:
            src_pts16, tgt_warped_pts16, final_lbl = s1, t1, l1

        _, _, _, _, jac_b = compute_tps_jacobian(src_pts16, tgt_warped_pts16, c_f_px, f_mask16, step=8)
        n_perim_cnt = sum(1 for x in final_lbl if x == "perim")
        n_t1_cnt = 0
        n_t2_cnt = sum(1 for x in final_lbl if x == "internal")
        jac_pruned = 0
        fold_pct = round(float(jac_b["fold_pct"]), 4)
        min_det_j = round(float(jac_b["min_detj"]), 3)
        max_det_j = round(float(jac_b["max_detj"]), 3)

    src_mm, tgt_mm = [], []
    for (fx, fy), (wx, wy) in zip(src_pts16, tgt_warped_pts16):
        mx = M_f2m[0, 0] * wx + M_f2m[0, 1] * wy + M_f2m[0, 2]
        my = M_f2m[1, 0] * wx + M_f2m[1, 1] * wy + M_f2m[1, 2]
        src_mm.append(px16_to_mm((fx, fy), s_f16, fw0, fh0, px_um_f))
        tgt_mm.append(px16_to_mm((mx, my), s_m16, mw0, mh0, px_um_m))

    corners_tgt_mm = []
    for cx_mm, cy_mm in corners_mm:
        fx16, fy16 = mm_to_px16((cx_mm, cy_mm), s_f16, fw0, fh0, px_um_f)
        mx16 = M_f2m[0, 0] * fx16 + M_f2m[0, 1] * fy16 + M_f2m[0, 2]
        my16 = M_f2m[1, 0] * fx16 + M_f2m[1, 1] * fy16 + M_f2m[1, 2]
        corners_tgt_mm.append(px16_to_mm((mx16, my16), s_m16, mw0, mh0, px_um_m))

    all_src_mm = corners_mm + src_mm
    all_tgt_mm = corners_tgt_mm + tgt_mm
    warpy_obj = build_warpy_json(fw0, fh0, px_um_f, mw0, mh0, px_um_m, all_src_mm, all_tgt_mm)

    # プレビュー生成
    os.makedirs(preview_dir, exist_ok=True)
    all_f_px = np.vstack([c_f_px, src_pts16])
    all_w_px = np.vstack([c_f_px, tgt_warped_pts16])
    tps_inv = RBFInterpolator(all_f_px, all_w_px, kernel="thin_plate_spline")
    sub_y, sub_x = np.mgrid[0:hf16:4, 0:wf16:4]
    mapped = tps_inv(np.column_stack([sub_x.ravel(), sub_y.ravel()]))
    map_x = cv2.resize(mapped[:, 0].reshape(sub_y.shape).astype(np.float32), (wf16, hf16), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(mapped[:, 1].reshape(sub_y.shape).astype(np.float32), (wf16, hf16), interpolation=cv2.INTER_LINEAR)
    m_16_tps = cv2.remap(m_16_rigid, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    f_inv = 255 - cv2.cvtColor(f_16, cv2.COLOR_RGB2GRAY)
    m_rig_inv = 255 - cv2.cvtColor(m_16_rigid, cv2.COLOR_RGB2GRAY)
    m_tps_inv = 255 - cv2.cvtColor(m_16_tps, cv2.COLOR_RGB2GRAY)
    ov_rigid = np.stack([m_rig_inv, f_inv, m_rig_inv], axis=2)
    ov_tps = np.stack([m_tps_inv, f_inv, m_tps_inv], axis=2)

    vis_dots = f_16.copy()
    for (fx, fy), lbl in zip(src_pts16, final_lbl):
        if lbl == "perim":
            col = (0, 210, 0)
        elif lbl == "tier1_lumen":
            col = (255, 0, 220)
        else:
            col = (0, 120, 255)
        cv2.circle(vis_dots, (int(fx), int(fy)), 14, col, -1)
        cv2.circle(vis_dots, (int(fx), int(fy)), 15, (0, 0, 0), 2)

    sv = 0.35
    vis_all = np.hstack([
        cv2.resize(ov_rigid, (0, 0), fx=sv, fy=sv),
        cv2.resize(ov_tps, (0, 0), fx=sv, fy=sv),
        cv2.resize(vis_dots, (0, 0), fx=sv, fy=sv),
    ])
    stem = os.path.splitext(mname)[0]
    preview_path = os.path.join(preview_dir, f"{mid}_{stem}_preview.png")
    cv2.imwrite(preview_path, cv2.cvtColor(vis_all, cv2.COLOR_RGB2BGR))

    elapsed = time.time() - t0
    if not dry_run:
        if os.path.exists(tf_path) and not out_json_dir:
            bak_path = tf_path + ".bak_pre_auto"
            if not os.path.exists(bak_path):
                shutil.copy2(tf_path, bak_path)
        with open(tf_path, "w", encoding="utf-8") as f:
            json.dump(warpy_obj, f, indent=2)
        print(f"  [SAVED] {tf_path} (total pts={len(all_src_mm)}, score={mean_ncc:.3f}, Fold={fold_pct:.2f}%, {elapsed:.1f}s)")
    else:
        print(f"  [DRY-RUN] total pts={len(all_src_mm)}, score={mean_ncc:.3f}, Fold={fold_pct:.2f}%, preview={preview_path}")

    return {
        "case_id": case_id,
        "fixed_id": fid,
        "moving_id": mid,
        "moving_name": mname,
        "mode": mode,
        "status": "dry_run" if dry_run else "saved",
        "points": len(all_src_mm),
        "n_perim": n_perim_cnt,
        "n_tier1_lumen": n_t1_cnt,
        "n_tier2_or_int": n_t2_cnt,
        "ecc_corr": round(float(ecc_corr), 4),
        "mean_ncc": round(float(mean_ncc), 4),
        "fold_pct": fold_pct,
        "min_det_j": min_det_j,
        "max_det_j": max_det_j,
        "jac_pruned": jac_pruned,
        "runtime_sec": round(elapsed, 2),
        "preview_path": preview_path,
    }


def main():
    import re
    from collections import defaultdict

    parser = argparse.ArgumentParser(description="Auto-generate Warpy Rigid + TPS landmarks for QuPath pairs.")
    parser.add_argument("project", help="Path to QuPath project directory or project.qpproj")
    parser.add_argument("--fixed-id", type=int, default=None, help="Fixed (HE) entry ID")
    parser.add_argument("--moving-ids", default="", help="Comma-separated Moving entry IDs (e.g. 23 or 26,27)")
    parser.add_argument("--all-cases", action="store_true", help="Process all HE->IHC pairs across the entire project")
    parser.add_argument("--exclude-cases", default="", help="Comma-separated case IDs to skip (e.g. P005)")
    parser.add_argument("--skip-ge-pts", type=int, default=6, help="Skip pairs already having >= N pts unless --force (default: 6)")
    parser.add_argument("--preview-dir", default="", help="Output directory for preview PNGs")
    parser.add_argument("--perim", type=int, default=60, help="Target perimeter landmark count (default: 60)")
    parser.add_argument("--internal", type=int, default=45, help="Target internal landmark count (default: 45)")
    parser.add_argument("--min-spacing-um", type=float, default=500.0, help="Minimum physical spacing between dots in um (default: 500)")
    parser.add_argument("--use-existing-rigid", action="store_true", help="Use manual Rigid pose from existing transform_*.json")
    parser.add_argument("--pass1-radius", type=int, default=48, help="Pass 1 NCC search radius in 16x px (default: 48)")
    parser.add_argument("--edge-tight", action="store_true", help="Place perimeter landmarks closer to outer tissue edge (15-45um)")
    parser.add_argument("--force", action="store_true", help="Overwrite even if >= skip-ge-pts already exist")
    parser.add_argument("--dry-run", action="store_true", help="Generate preview only without writing transform JSON")
    parser.add_argument("--mode", choices=["armb", "armc"], default="armb", help="Landmark engine mode: armb (legacy) or armc (frozen V5 C1+C3+C5)")
    parser.add_argument("--out-json-dir", default="", help="Write transform_<mid>_<fid>.json to this external dir instead of project/data/")
    parser.add_argument("--summary-csv", default="", help="Optional CSV path to save per-pair run summary metrics")
    args = parser.parse_args()

    qpproj = resolve_project_path(args.project)
    proj_dir = os.path.dirname(qpproj)
    proj_name = os.path.basename(proj_dir)
    preview_dir = args.preview_dir or os.path.join(
        r"<PATH_TO_LOCAL_DATA>",
        proj_name,
    )

    with open(qpproj, "r", encoding="utf-8") as f:
        proj = json.load(f)
    by_id = {int(img["entryID"]): img for img in proj.get("images", [])}

    tasks: list[tuple[dict, dict]] = []
    if args.all_cases:
        exclude = {x.strip() for x in args.exclude_cases.split(",") if x.strip()}
        cases = defaultdict(lambda: {"he": [], "ihc": []})
        for img in proj.get("images", []):
            name = img.get("imageName", "")
            base = name.split(" ")[0]
            m = re.match(r"^([^_]+)_", base)
            cid = m.group(1) if m else base
            if cid in exclude or "(" in name:
                continue
            if re.search(r"(^|_)HE(\.|$)", base, re.IGNORECASE):
                cases[cid]["he"].append(img)
            else:
                cases[cid]["ihc"].append(img)
        for cid, grp in cases.items():
            if not grp["he"]:
                continue
            f_entry = grp["he"][0]
            for m_entry in grp["ihc"]:
                tasks.append((f_entry, m_entry))
    else:
        if args.fixed_id is None or not args.moving_ids:
            raise ValueError("Specify --fixed-id and --moving-ids, or use --all-cases.")
        if args.fixed_id not in by_id:
            raise ValueError(f"Fixed entry ID {args.fixed_id} not found.")
        f_entry = by_id[args.fixed_id]
        for x in args.moving_ids.split(","):
            if x.strip():
                mid = int(x.strip())
                if mid in by_id:
                    tasks.append((f_entry, by_id[mid]))
                else:
                    print(f"[WARN] Moving entry ID {mid} not found, skipping.")

    results = []
    for i, (f_entry, m_entry) in enumerate(tasks, 1):
        print(f"\n=== [{i}/{len(tasks)}] ===")
        res = process_pair(
            proj_dir=proj_dir,
            fixed_entry=f_entry,
            moving_entry=m_entry,
            preview_dir=preview_dir,
            n_perim=args.perim,
            n_internal=args.internal,
            min_spacing_um=args.min_spacing_um,
            skip_ge_pts=args.skip_ge_pts,
            use_existing_rigid=args.use_existing_rigid,
            pass1_radius=args.pass1_radius,
            edge_tight=args.edge_tight,
            force=args.force,
            dry_run=args.dry_run,
            mode=args.mode,
            out_json_dir=args.out_json_dir,
        )
        results.append(res)

    if args.summary_csv and results:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_csv)), exist_ok=True)
        with open(args.summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"[SUMMARY CSV] Saved {len(results)} rows -> {args.summary_csv}")

    saved = [r for r in results if r["status"] == "saved"]
    skipped = [r for r in results if r["status"] == "skipped_done"]
    failed = [r for r in results if r["status"] not in ("saved", "skipped_done", "dry_run")]
    print(f"\n[SUMMARY] total={len(results)} | saved={len(saved)} | skipped={len(skipped)} | failed={len(failed)}")
    if saved:
        nccs = [r["mean_ncc"] for r in saved]
        pts = [r["points"] for r in saved]
        folds = [r["fold_pct"] for r in saved]
        print(f"          points range: {min(pts)}..{max(pts)}, score range: {min(nccs):.3f}..{max(nccs):.3f} (mean={np.mean(nccs):.3f}), max_fold={max(folds):.2f}%")


if __name__ == "__main__":
    main()
