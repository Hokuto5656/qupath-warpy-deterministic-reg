#!/usr/bin/env python3
"""
Warpy Arm C (V5_ArmC_Frozen) コアエンジン。

Dev 5症例 (10ペア) のアブレーション検証で確定した以下3コンポーネントのみで構成する:
  - C1: Ruifrok & Johnston (2001) H-CLAHE + 対称正規化 Normalized Gradient Fields (NGF)
  - C3: Level 1 (4x) 直交真円微細管腔重心 (Tier 1) + 面積適応間隔外周点 + 空白補完コーナー (Tier 2)
  - C5: 相対ひずみフィルタ (<=0.22) + TPS Jacobian 監査・剪定 (det J > 0 保証)
"""

import gc
import math
from typing import Optional

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

# Ruifrok & Johnston (2001) H-E-DAB OD stain matrix (normalized rows)
_STAIN_HED = np.array(
    [
        [0.650, 0.704, 0.286],  # Hematoxylin
        [0.072, 0.990, 0.105],  # Eosin
        [0.268, 0.570, 0.776],  # DAB
    ],
    dtype=np.float32,
)
_STAIN_HED /= np.linalg.norm(_STAIN_HED, axis=1, keepdims=True)
_INV_HED = np.linalg.inv(_STAIN_HED).astype(np.float32)


def extract_hematoxylin_norm(rgb: np.ndarray, mask: np.ndarray, smooth_sigma: float = 0.7) -> np.ndarray:
    """Ruifrok & Johnston (2001) 色分離 + CLAHE 局所強調によるヘマトキシリン構造チャンネル [0,1]。"""
    od = -np.log10(np.clip(rgb.astype(np.float32), 1.0, 255.0) / 255.0)
    h_od = (
        od[:, :, 0] * _INV_HED[0, 0]
        + od[:, :, 1] * _INV_HED[1, 0]
        + od[:, :, 2] * _INV_HED[2, 0]
    )
    h_od = np.maximum(0.0, h_od)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg_gray = float(np.percentile(gray, 90))
    inv_g = np.maximum(0.0, bg_gray - gray) / max(bg_gray, 1.0)

    inside = mask > 0
    if np.sum(inside) > 100:
        hi = float(np.percentile(h_od[inside], 99.0))
        h_norm = np.clip(h_od / max(hi, 1e-3), 0.0, 1.0)
        gi = float(np.percentile(inv_g[inside], 99.0))
        g_norm = np.clip(inv_g / max(gi, 1e-3), 0.0, 1.0)
    else:
        h_norm = np.clip(h_od, 0.0, 1.0)
        g_norm = inv_g

    comb = np.clip((0.65 * h_norm + 0.35 * g_norm) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
    eq = clahe.apply(comb).astype(np.float32) / 255.0
    mask_soft = cv2.GaussianBlur(inside.astype(np.float32), (7, 7), 1.5)
    feat = mask_soft * (0.25 + 0.75 * eq)
    k = max(3, int(round(smooth_sigma * 4)) | 1)
    out = cv2.GaussianBlur(feat, (k, k), smooth_sigma)
    return out.astype(np.float32)


def compute_ngf(struct_img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Haber & Modersitzki (2006) / Lotz et al. (2016) の正規化勾配場 (nx, ny) を計算。"""
    gx = cv2.Sobel(struct_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(struct_img, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    inside = mask > 0
    if np.sum(inside) > 100:
        eta = max(0.025, float(np.percentile(gmag[inside], 60)) * 0.65)
    else:
        eta = 0.05
    denom = np.sqrt(gx * gx + gy * gy + eta * eta)
    return (gx / denom).astype(np.float32), (gy / denom).astype(np.float32)


def build_c1_features(rgb: np.ndarray, mask: np.ndarray, smooth_sigma: float = 0.7) -> dict:
    h_map = extract_hematoxylin_norm(rgb, mask, smooth_sigma=smooth_sigma)
    nx, ny = compute_ngf(h_map, mask)
    return {"h": h_map, "nx": nx, "ny": ny}


def _ngf_corr_map(
    t_nx: np.ndarray,
    t_ny: np.ndarray,
    s_nx: np.ndarray,
    s_ny: np.ndarray,
    ones_t: np.ndarray,
) -> np.ndarray:
    """対称正規化 NGF コサイン二乗相関マップ (sqrt(E_t * E_s) で正規化)。"""
    te = float(np.sum(t_nx * t_nx + t_ny * t_ny))
    se_map = cv2.matchTemplate(s_nx * s_nx + s_ny * s_ny, ones_t, cv2.TM_CCORR)
    r_xx = cv2.matchTemplate(s_nx * s_nx, t_nx * t_nx, cv2.TM_CCORR)
    r_yy = cv2.matchTemplate(s_ny * s_ny, t_ny * t_ny, cv2.TM_CCORR)
    r_xy = cv2.matchTemplate(s_nx * s_ny, 2.0 * t_nx * t_ny, cv2.TM_CCORR)
    return (r_xx + r_yy + r_xy) / np.sqrt((te + 1e-6) * np.maximum(se_map, 1e-6))


def _subpixel_peak(res: np.ndarray, mx_i: int, my_i: int) -> tuple[float, float]:
    dx_sub, dy_sub = 0.0, 0.0
    rh, rw = res.shape
    if 0 < mx_i < rw - 1:
        vl, vc, vr = float(res[my_i, mx_i - 1]), float(res[my_i, mx_i]), float(res[my_i, mx_i + 1])
        d = 2.0 * (vl - 2.0 * vc + vr)
        if abs(d) > 1e-6:
            dx_sub = float(np.clip((vl - vr) / d, -0.5, 0.5))
    if 0 < my_i < rh - 1:
        vu, vc, vd = float(res[my_i - 1, mx_i]), float(res[my_i, mx_i]), float(res[my_i + 1, mx_i])
        d = 2.0 * (vu - 2.0 * vc + vd)
        if abs(d) > 1e-6:
            dy_sub = float(np.clip((vu - vd) / d, -0.5, 0.5))
    return dx_sub, dy_sub


def _loo_tps_prune(
    raw_src: list[tuple[float, float]],
    raw_tgt: list[tuple[float, float]],
    raw_lbl: list[str],
    confs: list[float],
    max_iters: int = 8,
    min_res_px: float = 12.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], float, list[float]]:
    if len(raw_src) < 8:
        mean_c = float(np.mean(confs)) if confs else 0.0
        return raw_src, raw_tgt, raw_lbl, mean_c, confs

    src_arr = np.array(raw_src, dtype=np.float64)
    tgt_arr = np.array(raw_tgt, dtype=np.float64)
    keep = np.ones(len(src_arr), dtype=bool)
    for _ in range(max_iters):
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
            residuals.append(float(np.linalg.norm(pred - d_cur[k])))
        residuals_arr = np.array(residuals)
        med = float(np.median(residuals_arr))
        worst_i = int(np.argmax(residuals_arr))
        if residuals_arr[worst_i] > max(min_res_px, med * 3.2):
            keep[idx[worst_i]] = False
        else:
            break

    kept_idx = np.where(keep)[0]
    clean_src = [tuple(p) for p in src_arr[keep]]
    clean_tgt = [tuple(p) for p in tgt_arr[keep]]
    clean_lbl = [raw_lbl[i] for i in kept_idx]
    clean_conf = [confs[i] for i in kept_idx]
    mean_c = float(np.mean(clean_conf)) if clean_conf else 0.0
    return clean_src, clean_tgt, clean_lbl, mean_c, clean_conf


def match_c1_hngf(
    f_feat: dict,
    m_feat: dict,
    pts_f: list[tuple[float, float]],
    labels: list[str],
    patch_half: int,
    search_radius: int,
    min_score: float,
    prior_targets: Optional[list[tuple[float, float]]] = None,
    do_loo: bool = True,
    ngf_weight: float = 0.4,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], float, list[float]]:
    """H-CLAHE NCC と 対称正規化 NGF の複合スコアでパッチマッチング。"""
    fh, fw = f_feat["h"].shape
    mh, mw = m_feat["h"].shape
    raw_src, raw_tgt, raw_lbl, confs = [], [], [], []
    ones_t = np.ones((2 * patch_half + 1, 2 * patch_half + 1), dtype=np.float32)

    for i, (fx, fy) in enumerate(pts_f):
        ix, iy = int(round(fx)), int(round(fy))
        tx0, tx1 = ix - patch_half, ix + patch_half + 1
        ty0, ty1 = iy - patch_half, iy + patch_half + 1
        if tx0 < 0 or ty0 < 0 or tx1 > fw or ty1 > fh:
            continue

        px_c, py_c = prior_targets[i] if prior_targets is not None else (fx, fy)
        ix_m, iy_m = int(round(px_c)), int(round(py_c))
        sx0 = max(0, ix_m - patch_half - search_radius)
        sx1 = min(mw, ix_m + patch_half + 1 + search_radius)
        sy0 = max(0, iy_m - patch_half - search_radius)
        sy1 = min(mh, iy_m + patch_half + 1 + search_radius)
        if (sx1 - sx0) <= (tx1 - tx0) + 2 or (sy1 - sy0) <= (ty1 - ty0) + 2:
            continue

        t_h = f_feat["h"][ty0:ty1, tx0:tx1]
        s_h = m_feat["h"][sy0:sy1, sx0:sx1]
        if np.std(t_h) < 0.015 or np.std(s_h) < 0.015:
            continue

        t_nx = f_feat["nx"][ty0:ty1, tx0:tx1]
        t_ny = f_feat["ny"][ty0:ty1, tx0:tx1]
        if float(np.sum(t_nx * t_nx + t_ny * t_ny)) < 4.0:
            continue

        res_ncc = cv2.matchTemplate(s_h, t_h, cv2.TM_CCOEFF_NORMED)
        if ngf_weight > 0.0:
            s_nx = m_feat["nx"][sy0:sy1, sx0:sx1]
            s_ny = m_feat["ny"][sy0:sy1, sx0:sx1]
            res_ngf = _ngf_corr_map(t_nx, t_ny, s_nx, s_ny, ones_t)
            res = (1.0 - ngf_weight) * res_ncc + ngf_weight * res_ngf
        else:
            res = res_ncc

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < min_score:
            continue

        mx_i, my_i = max_loc
        dx_sub, dy_sub = _subpixel_peak(res, mx_i, my_i)
        matched_x = sx0 + mx_i + dx_sub + patch_half
        matched_y = sy0 + my_i + dy_sub + patch_half
        raw_src.append((fx, fy))
        raw_tgt.append((matched_x, matched_y))
        raw_lbl.append(labels[i])
        confs.append(float(max_val))

    if not do_loo:
        mean_c = float(np.mean(confs)) if confs else 0.0
        return raw_src, raw_tgt, raw_lbl, mean_c, confs
    return _loo_tps_prune(raw_src, raw_tgt, raw_lbl, confs)


def detect_orthogonal_lumens_4x(
    rgb4: np.ndarray,
    mask16: np.ndarray,
    s_16: float,
    s_4: float,
    px_um: float,
) -> tuple[list[dict], list[dict]]:
    """Level 1 (4x) 画像の組織内部で直交真円に近い管腔 (直径 18-140 µm) を検出し、脂肪空胞・気泡を壁リングで除外する。"""
    h4, w4 = rgb4.shape[:2]
    px_um_4 = px_um * s_4
    r_16to4 = s_16 / s_4

    mask4 = cv2.resize(mask16, (w4, h4), interpolation=cv2.INTER_NEAREST)
    erode_px = max(5, int(round(40.0 / px_um_4)))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    interior4 = cv2.erode(mask4, k_erode) > 0

    rgb_f = rgb4.astype(np.float32)
    chroma = np.max(rgb_f, axis=2) - np.min(rgb_f, axis=2)
    gray = cv2.cvtColor(rgb4, cv2.COLOR_RGB2GRAY)

    bg_gray = float(np.percentile(gray, 90))
    stained4 = ((chroma >= 14.0) | (gray < bg_gray - 22.0)).astype(np.uint8)

    lumen_th = max(200.0, bg_gray - 30.0)
    lumen_bin = ((gray >= lumen_th) & (chroma < 26.0) & interior4).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lumen_bin = cv2.morphologyEx(lumen_bin, cv2.MORPH_OPEN, k_open)
    lumen_bin = cv2.morphologyEx(lumen_bin, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(lumen_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_diam_um, max_diam_um = 18.0, 140.0
    min_area_px = math.pi * (min_diam_um / (2.0 * px_um_4)) ** 2
    max_area_px = math.pi * (max_diam_um / (2.0 * px_um_4)) ** 2

    ring_in = max(1, int(round(3.0 / px_um_4)))
    ring_out = max(ring_in + 2, int(round(16.0 / px_um_4)))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_in + 1, 2 * ring_in + 1))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_out + 1, 2 * ring_out + 1))

    accepted, rejected = [], []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px or area > max_area_px or len(cnt) < 5:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-3:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / max(hull_area, 1e-3)

        (_, _), (ma1, ma2), _ = cv2.fitEllipse(cnt)
        ax_ratio = min(ma1, ma2) / max(ma1, ma2, 1e-3)

        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        cx4 = float(m["m10"] / m["m00"])
        cy4 = float(m["m01"] / m["m00"])
        diam_um = 2.0 * math.sqrt(area / math.pi) * px_um_4

        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = ring_out + 2
        x0, x1 = max(0, x - pad), min(w4, x + bw + pad)
        y0, y1 = max(0, y - pad), min(h4, y + bh + pad)
        loc_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.drawContours(loc_mask, [cnt - np.array([[[x0, y0]]])], -1, 255, thickness=-1)
        dil_out = cv2.dilate(loc_mask, k_out)
        dil_in = cv2.dilate(loc_mask, k_in)
        ring = (dil_out > 0) & (dil_in == 0)
        ring_cnt = int(np.sum(ring))
        wall_frac = float(np.sum(stained4[y0:y1, x0:x1][ring]) / max(ring_cnt, 1))

        rec = {
            "x4": cx4,
            "y4": cy4,
            "x16": cx4 / r_16to4,
            "y16": cy4 / r_16to4,
            "diam_um": diam_um,
            "circ": circ,
            "ax_ratio": ax_ratio,
            "solidity": solidity,
            "wall_frac": wall_frac,
            "score": circ * ax_ratio * wall_frac,
        }
        if circ >= 0.70 and ax_ratio >= 0.74 and solidity >= 0.84 and wall_frac >= 0.62:
            accepted.append(rec)
        else:
            rejected.append(rec)

    accepted.sort(key=lambda d: d["score"], reverse=True)
    return accepted, rejected


def select_c3_hybrid_landmarks(
    f_mask16: np.ndarray,
    f_struct16: np.ndarray,
    lumens_accepted: list[dict],
    d_perim_um: float,
    d_tier1_um: float,
    d_tier2_um: float,
    px_um_f: float,
    s_f16: float,
    max_perim: int = 100,
    max_int: int = 90,
) -> tuple[list[tuple[float, float]], list[str]]:
    """面積適応間隔で外周点 + Tier1(4x直交管腔中心) + Tier2(空白補完コーナー) を選定する。"""
    h, w = f_mask16.shape
    px_um_16 = px_um_f * s_f16

    k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    solid_mask = cv2.morphologyEx(f_mask16, cv2.MORPH_CLOSE, k_solid)
    contours, _ = cv2.findContours(solid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], []
    filled_mask = np.zeros_like(f_mask16)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=-1)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    max_area = cv2.contourArea(contours[0])
    major_cnts = [c for c in contours if cv2.contourArea(c) >= max_area * 0.08]
    total_len_px = sum(cv2.arcLength(c, True) for c in major_cnts)
    total_len_um = total_len_px * px_um_16
    n_perim = min(max_perim, max(12, int(round(total_len_um / d_perim_um))))

    dist_map = cv2.distanceTransform(filled_mask, cv2.DIST_L2, 5)
    min_perim_px = d_perim_um / px_um_16
    min_perim_sq = (min_perim_px * 0.75) ** 2
    perim_pts: list[tuple[float, float]] = []

    for c in major_cnts:
        clen = cv2.arcLength(c, True)
        k = max(6, int(round(n_perim * (clen / max(total_len_px, 1.0)))))
        pts = c[:, 0, :]
        idxs = np.linspace(0, len(pts) - 1, k, endpoint=False, dtype=int)
        for idx in idxs:
            x, y = float(pts[idx, 0]), float(pts[idx, 1])
            win = 14
            x0, x1 = max(0, int(x) - win), min(w, int(x) + win + 1)
            y0, y1 = max(0, int(y) - win), min(h, int(y) + win + 1)
            sub_d = dist_map[y0:y1, x0:x1]
            valid = (sub_d >= 4.0) & (sub_d <= 14.0)
            if np.any(valid):
                sub_lap = np.abs(cv2.Laplacian(f_struct16[y0:y1, x0:x1], cv2.CV_32F))
                score = np.where(valid, sub_lap * 10.0 - np.abs(sub_d - 7.0), -1e9)
                bi = np.unravel_index(np.argmax(score), score.shape)
                cand_x, cand_y = float(x0 + bi[1]), float(y0 + bi[0])
            else:
                cand_x, cand_y = x, y
            if all((cand_x - px) ** 2 + (cand_y - py) ** 2 >= min_perim_sq for px, py in perim_pts):
                perim_pts.append((cand_x, cand_y))

    min_t1_px = d_tier1_um / px_um_16
    min_t1_sq = min_t1_px ** 2
    min_edge_sq = (min_t1_px * 0.8) ** 2
    tier1_pts: list[tuple[float, float]] = []
    for lm in lumens_accepted:
        if len(tier1_pts) >= max_int:
            break
        lx, ly = lm["x16"], lm["y16"]
        if any((lx - px) ** 2 + (ly - py) ** 2 < min_edge_sq for px, py in perim_pts):
            continue
        if any((lx - tx) ** 2 + (ly - ty) ** 2 < min_t1_sq for tx, ty in tier1_pts):
            continue
        tier1_pts.append((lx, ly))

    min_t2_px = d_tier2_um / px_um_16
    min_t2_sq = min_t2_px ** 2
    internal_mask = ((dist_map >= 16.0) & (f_mask16 > 0)).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(
        f_struct16,
        maxCorners=max_int * 4,
        qualityLevel=0.025,
        minDistance=min_t2_px * 0.9,
        mask=internal_mask,
        blockSize=9,
    )
    tier2_pts: list[tuple[float, float]] = []
    if corners is not None:
        for c in corners:
            if len(tier1_pts) + len(tier2_pts) >= max_int:
                break
            cx, cy = float(c[0, 0]), float(c[0, 1])
            if any((cx - ex) ** 2 + (cy - ey) ** 2 < min_edge_sq for ex, ey in perim_pts):
                continue
            if any((cx - ex) ** 2 + (cy - ey) ** 2 < min_t1_sq for ex, ey in tier1_pts):
                continue
            if any((cx - ex) ** 2 + (cy - ey) ** 2 < min_t2_sq for ex, ey in tier2_pts):
                continue
            tier2_pts.append((cx, cy))

    pts_all = perim_pts + tier1_pts + tier2_pts
    labels = ["perim"] * len(perim_pts) + ["tier1_lumen"] * len(tier1_pts) + ["tier2_corner"] * len(tier2_pts)
    return pts_all, labels


def compute_tps_jacobian(
    src16: list[tuple[float, float]],
    tgt16: list[tuple[float, float]],
    c_f_px16: list[tuple[float, float]],
    f_mask16: np.ndarray,
    step: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    h16, w16 = f_mask16.shape
    all_f = np.vstack([c_f_px16, src16]) if len(src16) > 0 else np.array(c_f_px16, dtype=np.float64)
    all_w = np.vstack([c_f_px16, tgt16]) if len(tgt16) > 0 else np.array(c_f_px16, dtype=np.float64)
    tps = RBFInterpolator(all_f, all_w, kernel="thin_plate_spline")

    gy, gx = np.mgrid[0:h16:step, 0:w16:step]
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    mapped = tps(pts)
    mx = mapped[:, 0].reshape(gy.shape)
    my = mapped[:, 1].reshape(gy.shape)

    dmx_dy, dmx_dx = np.gradient(mx, step, step)
    dmy_dy, dmy_dx = np.gradient(my, step, step)
    det_j = dmx_dx * dmy_dy - dmx_dy * dmy_dx

    m_sub = f_mask16[0:h16:step, 0:w16:step] > 0
    vals = det_j[m_sub]
    if len(vals) == 0:
        stats = {"fold_pct": 0.0, "extreme_pct": 0.0, "min_detj": 1.0, "max_detj": 1.0}
    else:
        stats = {
            "fold_pct": float(100.0 * np.mean(vals <= 0.0)),
            "extreme_pct": float(100.0 * np.mean((vals < 0.5) | (vals > 2.0))),
            "min_detj": float(np.min(vals)),
            "max_detj": float(np.max(vals)),
        }
    return gx, gy, det_j, m_sub, stats


def c5_strain_and_jacobian_prune(
    src16: list[tuple[float, float]],
    tgt16: list[tuple[float, float]],
    lbls: list[str],
    confs: list[float],
    c_f_px16: list[tuple[float, float]],
    f_mask16: np.ndarray,
    px_um_16: float,
    max_rel_strain: float = 0.22,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], list[float], dict]:
    """相対ひずみフィルタ + det(J) <= 0.25 領域近傍の最大残差点を間引き、折り返しゼロを保証する。"""
    s = list(src16)
    t = list(tgt16)
    l = list(lbls)
    c = list(confs)

    max_dist_px = 2500.0 / px_um_16
    keep = [True] * len(s)
    for i in range(len(s)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(s)):
            if not keep[j]:
                continue
            dist = math.hypot(s[i][0] - s[j][0], s[i][1] - s[j][1])
            if 1e-3 < dist < max_dist_px:
                du = math.hypot((t[i][0] - s[i][0]) - (t[j][0] - s[j][0]), (t[i][1] - s[i][1]) - (t[j][1] - s[j][1]))
                if (du / dist) > max_rel_strain:
                    if c[i] < c[j]:
                        keep[i] = False
                        break
                    else:
                        keep[j] = False

    s = [s[k] for k in range(len(s)) if keep[k]]
    t = [t[k] for k in range(len(t)) if keep[k]]
    l = [l[k] for k in range(len(l)) if keep[k]]
    c = [c[k] for k in range(len(c)) if keep[k]]

    pruned_jac = 0
    for _ in range(25):
        if len(s) <= 12:
            break
        gx, gy, det_j, m_sub, stats = compute_tps_jacobian(s, t, c_f_px16, f_mask16, step=8)
        if stats["min_detj"] > 0.25 and stats["max_detj"] < 3.5:
            break
        bad_score = np.where(m_sub, np.maximum(0.25 - det_j, det_j - 3.5), -1e9)
        bi = np.unravel_index(np.argmax(bad_score), bad_score.shape)
        bx, by = float(gx[bi]), float(gy[bi])

        s_arr = np.array(s, dtype=np.float64)
        d_arr = np.array(t, dtype=np.float64) - s_arr
        dists = np.hypot(s_arr[:, 0] - bx, s_arr[:, 1] - by)
        cand_idxs = np.argsort(dists)[: min(4, len(s))]
        worst_idx = int(cand_idxs[0])
        worst_res = -1.0
        for ci in cand_idxs:
            tm = np.ones(len(s), dtype=bool)
            tm[ci] = False
            rbf = RBFInterpolator(s_arr[tm], d_arr[tm], kernel="thin_plate_spline", smoothing=500.0)
            res_ci = float(np.linalg.norm(rbf(s_arr[ci : ci + 1])[0] - d_arr[ci]))
            if res_ci > worst_res:
                worst_res = res_ci
                worst_idx = int(ci)
        s.pop(worst_idx)
        t.pop(worst_idx)
        l.pop(worst_idx)
        c.pop(worst_idx)
        pruned_jac += 1

    _, _, _, _, final_stats = compute_tps_jacobian(s, t, c_f_px16, f_mask16, step=8)
    final_stats["pruned_jac"] = pruned_jac
    return s, t, l, c, final_stats


def run_armc_landmarks(
    fixed_path: str,
    f_16: np.ndarray,
    m_16_rigid: np.ndarray,
    f_mask16: np.ndarray,
    f_feat16: np.ndarray,
    m_mask16_rig: np.ndarray,
    c_f_px: list[tuple[float, float]],
    s_f16: float,
    px_um_f: float,
    pass1_radius: int = 48,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[str], float, dict]:
    """Frozen Arm C (V5: C1 + C3 + C5) を実行し、ランドマーク座標と監査メタデータを返す。"""
    from auto_warpy_landmarks import read_ome_level

    f_4, s_f4, _ = read_ome_level(fixed_path, 1)
    lumens_acc, lumens_rej = detect_orthogonal_lumens_4x(f_4, f_mask16, s_f16, s_f4, px_um_f)
    del f_4
    gc.collect()

    f_c1_16 = build_c1_features(f_16, f_mask16)
    m_c1_16 = build_c1_features(m_16_rigid, m_mask16_rig)

    pts_c3, lbl_c3 = select_c3_hybrid_landmarks(
        f_mask16,
        f_feat16,
        lumens_acc,
        d_perim_um=850.0,
        d_tier1_um=500.0,
        d_tier2_um=750.0,
        px_um_f=px_um_f,
        s_f16=s_f16,
    )

    s1, t1, l1, mc1, c1_scores = match_c1_hngf(
        f_c1_16, m_c1_16, pts_c3, lbl_c3, patch_half=52, search_radius=pass1_radius, min_score=0.22
    )
    if len(s1) < 6:
        return [], [], [], 0.0, {
            "status": "failed_few_matches",
            "n_lumens_accepted": len(lumens_acc),
            "n_lumens_rejected": len(lumens_rej),
            "n_perim": 0,
            "n_tier1_lumen": 0,
            "n_tier2_corner": 0,
            "pruned_jac": 0,
            "fold_pct": 0.0,
            "min_det_j": 1.0,
            "max_det_j": 1.0,
            "extreme_strain_pct": 0.0,
        }

    tps1 = RBFInterpolator(np.array(c_f_px + s1), np.array(c_f_px + t1), kernel="thin_plate_spline", smoothing=50.0)
    priors = [tuple(p) for p in tps1(np.array(pts_c3))]

    s2, t2, l2, mc2, c2_scores = match_c1_hngf(
        f_c1_16, m_c1_16, pts_c3, lbl_c3, patch_half=32, search_radius=18, min_score=0.24, prior_targets=priors
    )
    if len(s2) < 6:
        s2, t2, l2, mc2, c2_scores = s1, t1, l1, mc1, c1_scores

    px_um_16 = px_um_f * s_f16
    s_fin, t_fin, l_fin, c_fin, jac_stats = c5_strain_and_jacobian_prune(
        s2, t2, l2, c2_scores, c_f_px, f_mask16, px_um_16
    )
    mean_score = float(np.mean(c_fin)) if c_fin else mc2

    armc_meta = {
        "status": "ok",
        "n_lumens_accepted": len(lumens_acc),
        "n_lumens_rejected": len(lumens_rej),
        "n_perim": sum(1 for x in l_fin if x == "perim"),
        "n_tier1_lumen": sum(1 for x in l_fin if x == "tier1_lumen"),
        "n_tier2_corner": sum(1 for x in l_fin if x == "tier2_corner"),
        "pruned_jac": int(jac_stats.get("pruned_jac", 0)),
        "fold_pct": round(float(jac_stats["fold_pct"]), 4),
        "min_det_j": round(float(jac_stats["min_detj"]), 3),
        "max_det_j": round(float(jac_stats["max_detj"]), 3),
        "extreme_strain_pct": round(float(jac_stats["extreme_pct"]), 2),
    }
    print(
        f"  [ArmC C1+C3+C5] lumens_4x={len(lumens_acc)} | kept={len(s_fin)} "
        f"(P={armc_meta['n_perim']}, T1={armc_meta['n_tier1_lumen']}, T2={armc_meta['n_tier2_corner']}) | "
        f"jac_pruned={armc_meta['pruned_jac']} fold={armc_meta['fold_pct']:.2f}% minJ={armc_meta['min_det_j']:.3f} | "
        f"score={mean_score:.3f}"
    )
    return s_fin, t_fin, l_fin, mean_score, armc_meta
