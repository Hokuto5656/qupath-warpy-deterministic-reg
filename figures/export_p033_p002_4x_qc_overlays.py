#!/usr/bin/env python3
"""Export authentic two-color (Red = H&E, Cyan = IHC) 4x visual QC overlays.

Generates clean publication-ready PNG overlays for institutional held-out cases
using read-only upstream OME-TIFFs and frozen Proposed (Arm C) Warpy transforms:
  - P033 (15.5 um median Expert Reference error; Pass)
  - P002 (63.1 um median Expert Reference error; Flagged Shift >= 50 um)

Outputs (RGB 8-bit PNG, no baked-in text labels) to Results/qc_overlays/:
  - P033_Proposed_4x_overlay.png          (1500 x 1000 px at 4x, 1.774 um/px)
  - P002_Proposed_4x_overlay.png          (1500 x 1000 px at 4x, 1.774 um/px)
  - P033_Proposed_wholeslide_overlay.png  (~1400 px wide whole-slide overview)
  - P002_Proposed_wholeslide_overlay.png  (~1400 px wide whole-slide overview)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "Results" / "qc_overlays"
DATA_DIR = Path("<PATH_TO_OME_TIFF_DIR>")
TF_DIR = Path("<PATH_TO_WARPY_TRANSFORMS_DIR>")

# True 4x downsampled Level 1 FOV (1500 x 1000 px ~= 2.66 x 1.77 mm at 1.774 um/px)
CROP_W_LVL1 = 1500
CROP_H_LVL1 = 1000
BASE_PX_UM = 0.44347864650317085

# Explicit Level-1 crop centers (cx, cy); None triggers automatic tissue-boundary selection.
# After visual inspection of whole-slide overlays, pin exact publication-grade coordinates here.
CASES = [
    {
        "case_id": "P033",
        "fixed_tif": DATA_DIR / "P033_HE.ome.tif",
        "moving_tif": DATA_DIR / "P033_CD103_CD8.ome.tif",
        "transform_json": TF_DIR / "transform_18_17.json",
        "crop_center_lvl1": (11100, 7300),
        "prefer_shift": False,
        "top_trim_frac": 0.065,
    },
    {
        "case_id": "P002",
        "fixed_tif": DATA_DIR / "P002_HE.ome.tif",
        "moving_tif": DATA_DIR / "P002_CD103_CD8.ome.tif",
        "transform_json": TF_DIR / "transform_16_15.json",
        "crop_center_lvl1": (6900, 8350),
        "prefer_shift": True,
        "top_trim_frac": 0.0,
    },
]


def _find_tps_dict(obj: object) -> dict | None:
    if isinstance(obj, dict):
        if "srcPts" in obj and "tgtPts" in obj:
            return obj
        for val in obj.values():
            res = _find_tps_dict(val)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for val in obj:
            res = _find_tps_dict(val)
            if res is not None:
                return res
    return None


def parse_warpy_json(json_path: Path) -> dict:
    """Parse Warpy InvertibleRealTransformSequence JSON into T0, TPS, T2."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    t0 = np.array(data["realTransform_0"]["affinetransform3d"], dtype=np.float64).reshape(3, 4)
    t2 = np.array(data["realTransform_2"]["affinetransform3d"], dtype=np.float64).reshape(3, 4)
    wt = _find_tps_dict(data["realTransform_1"])
    if wt is None:
        raise ValueError(f"Could not find srcPts/tgtPts in {json_path}")
    src_mm = np.column_stack([wt["srcPts"][0], wt["srcPts"][1]]).astype(np.float64)
    tgt_mm = np.column_stack([wt["tgtPts"][0], wt["tgtPts"][1]]).astype(np.float64)
    tps = RBFInterpolator(src_mm, tgt_mm, kernel="thin_plate_spline")
    return {"t0": t0, "t2": t2, "tps": tps}


def compute_remap_grid(
    x0: int,
    y0: int,
    w: int,
    h: int,
    scale_f: float,
    scale_m: float,
    wobj: dict,
    step: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (map_x, map_y) without edge-clamping artifacts."""
    pad = step * 2
    px0 = x0 - pad
    py0 = y0 - pad
    pw = w + 2 * pad
    ph = h + 2 * pad

    nx = max(2, int(np.ceil(pw / step)) + 1)
    ny = max(2, int(np.ceil(ph / step)) + 1)
    xs = np.linspace(px0, px0 + pw - 1, nx, dtype=np.float64)
    ys = np.linspace(py0, py0 + ph - 1, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    f_pts_lvl0 = np.column_stack([gx.ravel() * scale_f, gy.ravel() * scale_f])

    A0, b0 = wobj["t0"][:2, :2], wobj["t0"][:2, 3]
    A2, b2 = wobj["t2"][:2, :2], wobj["t2"][:2, 3]

    f_mm = f_pts_lvl0 @ A0.T + b0[None, :]
    m_mm = wobj["tps"](f_mm)
    m_pts_lvl0 = m_mm @ A2.T + b2[None, :]

    mx_c = (m_pts_lvl0[:, 0] / scale_m).reshape(gx.shape).astype(np.float32)
    my_c = (m_pts_lvl0[:, 1] / scale_m).reshape(gy.shape).astype(np.float32)

    mx_full = cv2.resize(mx_c, (pw, ph), interpolation=cv2.INTER_LINEAR)
    my_full = cv2.resize(my_c, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return mx_full[pad : pad + h, pad : pad + w], my_full[pad : pad + h, pad : pad + w]


def normalize_inverted(rgb: np.ndarray, p_low: float = 2.0, p_high: float = 99.6) -> np.ndarray:
    """Invert brightfield RGB to fluorescence-like signal with balanced tissue contrast."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inv = np.clip(255.0 - gray, 0.0, 255.0)
    # Estimate glass background from lower quantiles; stretch foreground tissue nicely.
    bg = float(np.percentile(inv, p_low + 8.0))
    tissue_px = inv[inv > bg + 12.0]
    if tissue_px.size < 200:
        hi = max(bg + 1.0, float(np.percentile(inv, p_high)))
    else:
        hi = max(bg + 1.0, float(np.percentile(tissue_px, p_high)))
    norm = np.clip((inv - bg) / (hi - bg), 0.0, 1.0)
    # Gentle gamma lift so thin tissue edges and double contours pop on dark background.
    norm = np.power(norm, 0.85)
    return (norm * 255.0).astype(np.uint8)


def make_red_cyan_overlay(
    fixed_rgb: np.ndarray,
    moving_warped_rgb: np.ndarray,
    fixed_norm_params: tuple[float, float] | None = None,
    moving_norm_params: tuple[float, float] | None = None,
) -> np.ndarray:
    """Build two-color overlay: Red = Fixed H&E, Cyan = Warped Moving IHC."""
    if fixed_norm_params is None:
        f_ch = normalize_inverted(fixed_rgb)
    else:
        f_ch = _apply_norm(fixed_rgb, *fixed_norm_params)
    if moving_norm_params is None:
        m_ch = normalize_inverted(moving_warped_rgb)
    else:
        m_ch = _apply_norm(moving_warped_rgb, *moving_norm_params)
    return np.dstack([f_ch, m_ch, m_ch])


def _estimate_norm_params(rgb: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inv = np.clip(255.0 - gray, 0.0, 255.0)
    # Use tissue-free border/low-percentile estimate for clean black glass background.
    bg = float(np.percentile(inv, 15.0))
    tissue_px = inv[inv > bg + 12.0]
    hi = float(np.percentile(tissue_px, 99.3)) if tissue_px.size >= 500 else float(np.percentile(inv, 99.5))
    return bg, max(bg + 10.0, hi)


def _apply_norm(rgb: np.ndarray, bg: float, hi: float) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inv = np.clip(255.0 - gray, 0.0, 255.0)
    norm = np.clip((inv - bg) / (hi - bg), 0.0, 1.0)
    norm = np.power(norm, 0.85)
    return (norm * 255.0).astype(np.uint8)


def find_tissue_bbox(f_ch: np.ndarray, m_ch: np.ndarray, pad: int = 40) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) bounding box of combined tissue signal."""
    comb = np.maximum(f_ch, m_ch)
    mask = (comb > 32).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return 0, 0, f_ch.shape[1], f_ch.shape[0]
    h, w = f_ch.shape
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad),
        min(h, int(ys.max()) + pad),
    )


def choose_auto_crop_center_lvl2(
    f_ch: np.ndarray,
    m_ch: np.ndarray,
    crop_w_lvl2: int,
    crop_h_lvl2: int,
    prefer_shift: bool,
) -> tuple[int, int]:
    """Pick a tissue-rich boundary crop center on Level 2 (16x)."""
    h, w = f_ch.shape
    half_w, half_h = crop_w_lvl2 // 2, crop_h_lvl2 // 2
    f_bin = (f_ch > 35).astype(np.float32)
    m_bin = (m_ch > 35).astype(np.float32)
    edge_f = cv2.Canny(f_ch, 40, 120).astype(np.float32) / 255.0
    diff = np.abs(f_ch.astype(np.float32) - m_ch.astype(np.float32)) / 255.0

    best_score = -1.0
    best_pt = (w // 2, h // 2)
    step = 25
    for cy in range(half_h, max(half_h + 1, h - half_h), step):
        for cx in range(half_w, max(half_w + 1, w - half_w), step):
            y0, y1 = cy - half_h, cy + half_h
            x0, x1 = cx - half_w, cx + half_w
            tf = float(np.mean(f_bin[y0:y1, x0:x1]))
            tm = float(np.mean(m_bin[y0:y1, x0:x1]))
            # Want a strong mix of tissue and glass background (true tissue boundary)
            if not (0.28 <= tf <= 0.72 and 0.25 <= tm <= 0.75):
                continue
            ed = float(np.mean(edge_f[y0:y1, x0:x1]))
            df = float(np.mean(diff[y0:y1, x0:x1]))
            if prefer_shift:
                score = df * 2.0 + ed * 1.5
            else:
                score = ed * 2.0 - df * 0.5
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)
    return best_pt


def process_case(cfg: dict) -> None:
    cid = cfg["case_id"]
    print(f"\n=== Processing {cid} ===")
    wobj = parse_warpy_json(cfg["transform_json"])

    with tifffile.TiffFile(cfg["fixed_tif"]) as tf_f, tifffile.TiffFile(cfg["moving_tif"]) as tf_m:
        s0_f = tf_f.series[0]
        s0_m = tf_m.series[0]
        h0_f, w0_f = s0_f.levels[0].shape[:2]
        h0_m, w0_m = s0_m.levels[0].shape[:2]

        # Level 2 (16x) whole-slide overlay
        f2 = s0_f.levels[2].asarray()
        m2 = s0_m.levels[2].asarray()
        sf2 = w0_f / f2.shape[1]
        sm2 = w0_m / m2.shape[1]
        print(f"  Level 2 shapes: fixed={f2.shape}, moving={m2.shape}, scale_f={sf2:.3f}, px_um={BASE_PX_UM * sf2:.3f}")

        f_params = _estimate_norm_params(f2)
        m_params = _estimate_norm_params(m2)
        print(f"  Norm params: fixed(bg={f_params[0]:.1f}, hi={f_params[1]:.1f}), moving(bg={m_params[0]:.1f}, hi={m_params[1]:.1f})")

        map_x2, map_y2 = compute_remap_grid(0, 0, f2.shape[1], f2.shape[0], sf2, sm2, wobj, step=8)
        m2_warped = cv2.remap(
            m2, map_x2, map_y2, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        ws_overlay = make_red_cyan_overlay(f2, m2_warped, f_params, m_params)
        top_trim = int(round(ws_overlay.shape[0] * float(cfg.get("top_trim_frac", 0.0))))
        bx0, by0, bx1, by1 = find_tissue_bbox(
            ws_overlay[top_trim:, :, 0], ws_overlay[top_trim:, :, 1], pad=45
        )
        by0 = max(top_trim, by0 + top_trim)
        by1 = min(ws_overlay.shape[0], by1 + top_trim)
        ws_crop = ws_overlay[by0:by1, bx0:bx1]
        target_w = 1400
        target_h = max(1, round(ws_crop.shape[0] * (target_w / ws_crop.shape[1])))
        ws_resized = cv2.resize(ws_crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
        ws_out = OUT_DIR / f"{cid}_Proposed_wholeslide_overlay.png"
        Image.fromarray(ws_resized, mode="RGB").save(ws_out)
        print(f"  Saved {ws_out.name} ({ws_resized.shape[1]}x{ws_resized.shape[0]} px), bbox_lvl2=({bx0},{by0})-({bx1},{by1})")

        # Level 1 (4x) crop coordinates
        h1_f, w1_f = s0_f.levels[1].shape[:2]
        sf1 = w0_f / w1_f
        sm1 = w0_m / s0_m.levels[1].shape[1]
        px_um_lvl1 = BASE_PX_UM * sf1

        if cfg["crop_center_lvl1"] is None:
            cw2 = round(CROP_W_LVL1 * (sf1 / sf2))
            ch2 = round(CROP_H_LVL1 * (sf1 / sf2))
            cx2, cy2 = choose_auto_crop_center_lvl2(
                ws_overlay[:, :, 0], ws_overlay[:, :, 1], cw2, ch2, cfg["prefer_shift"]
            )
            cx1 = int(round(cx2 * (sf2 / sf1)))
            cy1 = int(round(cy2 * (sf2 / sf1)))
        else:
            cx1, cy1 = cfg["crop_center_lvl1"]

        x0_1 = max(0, min(w1_f - CROP_W_LVL1, cx1 - CROP_W_LVL1 // 2))
        y0_1 = max(0, min(h1_f - CROP_H_LVL1, cy1 - CROP_H_LVL1 // 2))
        print(
            f"  Level 1 4x crop: x0={x0_1}, y0={y0_1}, size={CROP_W_LVL1}x{CROP_H_LVL1} "
            f"(center=({cx1},{cy1}), lvl0=({int(x0_1*sf1)},{int(y0_1*sf1)}), px_um={px_um_lvl1:.4f})"
        )

        # Read Level 1 images and remap only the ROI cleanly
        f1 = s0_f.levels[1].asarray()
        f1_crop = f1[y0_1:y0_1 + CROP_H_LVL1, x0_1:x0_1 + CROP_W_LVL1]
        del f1

        map_x1, map_y1 = compute_remap_grid(
            x0_1, y0_1, CROP_W_LVL1, CROP_H_LVL1, sf1, sm1, wobj, step=16
        )
        m1 = s0_m.levels[1].asarray()
        m1_warped = cv2.remap(
            m1, map_x1, map_y1, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        del m1

        overlay_4x = make_red_cyan_overlay(f1_crop, m1_warped, f_params, m_params)
        out_4x = OUT_DIR / f"{cid}_Proposed_4x_overlay.png"
        Image.fromarray(overlay_4x, mode="RGB").save(out_4x)
        print(f"  Saved {out_4x.name} ({overlay_4x.shape[1]}x{overlay_4x.shape[0]} px, {px_um_lvl1:.4f} um/px)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cfg in CASES:
        process_case(cfg)


if __name__ == "__main__":
    main()
