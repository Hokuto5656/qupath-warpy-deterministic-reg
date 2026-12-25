#!/usr/bin/env python3
r"""
Step B: 独立医師アノテーション GT (Rater 1 単独 または Rater 1..3 合議) を用いた
Held-out Test 12症例 × 3群 (Arm A / Arm B / Arm C + Pure Rigid) の正式物理 TRE (µm) 評価スクリプト。

機能:
  - 1名または複数名 (Rater 1..3) の CSV を受け取り、Level 0 物理座標 (fx0, fy0) -> (mx0_gt, my0_gt) を復元。
  - 複数名入力時は、Rater間誤差 (inter-rater spread / ICC 相当統計) と合議 (median) GT を自動計算。
  - Pure Rigid, Arm A, Arm B, Arm C の実 Warpy JSON (T0 -> TPS -> T2) で予測した座標との物理誤差 TRE (µm) を算出。
  - 全症例 (N=12) レベルの Friedman 検定 + Holm 補正 Wilcoxon + Bootstrap 95% CI + LMM + 30 µm 圏達成率を出力。
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_warpy_3arm_benchmark import (
    bootstrap_median_diff_ci,
    holm_bonferroni,
    mm_to_lvl0_px,
    parse_warpy_json,
    warp_points_fixed_to_moving_lvl,
)

OUT_DIR = REPO_ROOT / "results" / "warpy_3arm_benchmark"
KEY_CSV = OUT_DIR / "gt_192_case_key_private.csv"
MANIFEST_R1 = OUT_DIR / "gt_192_pack_rater1" / "manifest.js"

ARM_DIRS = {
    "ArmA": OUT_DIR / "armA_transforms",
    "ArmB": OUT_DIR / "armB_transforms",
    "ArmC": OUT_DIR / "armC_transforms",
}


def load_manifest_items(manifest_path: Path | None = None) -> dict[str, dict]:
    p = manifest_path if manifest_path is not None else MANIFEST_R1
    txt = p.read_text(encoding="utf-8")
    obj = json.loads(txt[len("window.GT_MANIFEST = ") :].rstrip().rstrip(";"))
    return {it["id"]: it for it in obj["items"]}


def load_rater_csv(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row.get("status") == "completed"
                and row.get("fx0")
                and row.get("fy0")
                and row.get("mx0")
                and row.get("my0")
            ):
                out[row["item_id"]] = {
                    "fx0": float(row["fx0"]),
                    "fy0": float(row["fy0"]),
                    "mx0": float(row["mx0"]),
                    "my0": float(row["my0"]),
                    "rater_id": row["rater_id"],
                }
    return out


def _anova_ms(mat: np.ndarray) -> tuple[int, int, float, float, float] | None:
    """Compute (n, k, msr, msc, mse) for two-way random effects ANOVA."""
    n, k = mat.shape
    if n < 3 or k < 2:
        return None
    grand = np.mean(mat)
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ssr = k * np.sum((row_means - grand) ** 2)
    ssc = n * np.sum((col_means - grand) ** 2)
    ss_tot = np.sum((mat - grand) ** 2)
    sse = ss_tot - ssr - ssc
    msr = float(ssr / (n - 1))
    msc = float(ssc / (k - 1))
    mse = float(sse / ((n - 1) * (k - 1)))
    return n, k, msr, msc, mse


def compute_icc_2_1(mat: np.ndarray) -> float:
    """Two-way random, single-measures absolute agreement ICC(2,1) for shape (n_targets, k_raters)."""
    res = _anova_ms(mat)
    if res is None:
        return float("nan")
    n, k, msr, msc, mse = res
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom > 1e-12 else float("nan")


def compute_icc_2_k(mat: np.ndarray) -> float:
    """Two-way random, average-measures absolute agreement ICC(2,k) for shape (n_targets, k_raters)."""
    res = _anova_ms(mat)
    if res is None:
        return float("nan")
    n, _, msr, msc, mse = res
    denom = msr + (msc - mse) / n
    return float((msr - mse) / denom) if denom > 1e-12 else float("nan")


def format_warp_strat_block(df_sub: pd.DataFrame) -> list[str]:
    """Return markdown table comparing High-Warp (Rigid > 30 um) vs Low-Warp (Rigid <= 30 um)."""
    out = [
        "",
        "### 剛体破綻度別 層別化解析（High-Warp 救済 vs Low-Warp 無害性・探索的記述統計）",
        "",
        "> **注意**: `tre_Rigid_um` で層別化して `ArmC vs Rigid` を比較するため、平均への回帰（Selection Bias）および症例内相関の影響を受けます。主効果の推測統計には Case-level / ランダム傾き LMM を用いてください。",
        "",
        "| Stratum | n_pts | Rigid Med | Arm A Med | Arm B Med | **Arm C Med** | Arm C `<=30 µm` | `ArmC vs Rigid` p (exploratory) | `ArmC vs ArmB` p (exploratory) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, mask in [
        ("High-Warp (`Rigid > 30 µm`)", df_sub["tre_Rigid_um"] > 30.0),
        ("Low-Warp (`Rigid <= 30 µm`)", df_sub["tre_Rigid_um"] <= 30.0),
    ]:
        s = df_sub[mask]
        if len(s) == 0:
            continue
        p_cr = safe_wilcoxon(s["tre_ArmC_um"].to_numpy(), s["tre_Rigid_um"].to_numpy())
        p_cb = safe_wilcoxon(s["tre_ArmC_um"].to_numpy(), s["tre_ArmB_um"].to_numpy())
        out.append(
            f"| {lbl} | {len(s)} ({100.0*len(s)/len(df_sub):.1f}%) | "
            f"{s['tre_Rigid_um'].median():.2f} | {s['tre_ArmA_um'].median():.2f} | "
            f"{s['tre_ArmB_um'].median():.2f} | **{s['tre_ArmC_um'].median():.2f}** | "
            f"{100.0*np.mean(s['tre_ArmC_um'] <= 30.0):.1f}% | {p_cr:.5g} | {p_cb:.5g} |"
        )
    return out


def format_lmm_block(df_sub: pd.DataFrame, heading: str) -> list[str]:
    """Fit pre-specified nested log(TRE) LMM (3-arm & 4-arm) with random slope sensitivity plus paired raw LMM."""
    lines = ["", f"### {heading}"]
    try:
        import statsmodels.formula.api as smf
    except ImportError as e:
        raise RuntimeError(
            "statsmodels is required for Primary LMM analysis but could not be imported."
        ) from e

    try:
        long4 = []
        for _, r in df_sub.iterrows():
            for arm in ["Rigid", "ArmA", "ArmB", "ArmC"]:
                val = float(r[f"tre_{arm}_um"])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite TRE value detected for item={r['item_id']}, arm={arm}: {val}")
                long4.append({
                    "case_id": r["case_id"],
                    "item_id": r["item_id"],
                    "arm": arm,
                    "tre_um": val,
                    "log_tre": math.log(max(val, 1e-6)),
                })
        d4 = pd.DataFrame(long4)
        d3 = d4[d4["arm"] != "Rigid"].copy()

        # Primary: Pre-specified log(TRE) with nested (1|case_id) + (1|item_id)
        m3_log = smf.mixedlm(
            "log_tre ~ C(arm, Treatment('ArmB'))",
            d3,
            groups=d3["case_id"],
            vc_formula={"item": "0 + C(item_id)"},
        ).fit(reml=True)
        k_c = "C(arm, Treatment('ArmB'))[T.ArmC]"
        k_a = "C(arm, Treatment('ArmB'))[T.ArmA]"
        b_c = float(m3_log.params[k_c])
        ci_c = m3_log.conf_int().loc[k_c]
        b_a = float(m3_log.params[k_a])
        lines.append(
            f"- **Pre-specified Nested Log-LMM (`log(TRE) ~ arm + (1|case_id) + (1|item_id)`, 3-arm $N={len(d3)}$)**: "
            f"Arm C vs Arm B = `{b_c:+.4f}` (`GMR={math.exp(b_c):.3f}`, 95% CI `[{math.exp(ci_c[0]):.3f}, {math.exp(ci_c[1]):.3f}]`, $p = {float(m3_log.pvalues[k_c]):.6g}$); "
            f"Arm A vs Arm B = `{b_a:+.4f}` (`GMR={math.exp(b_a):.3f}`, $p = {float(m3_log.pvalues[k_a]):.6g}$)"
        )

        # Sensitivity: 2-arm Random-slope Log-LMM with landmark random intercept
        try:
            d2_rs = d3[d3["arm"].isin(["ArmB", "ArmC"])].copy()
            m2_rs = smf.mixedlm(
                "log_tre ~ C(arm, Treatment('ArmB'))",
                d2_rs,
                groups=d2_rs["case_id"],
                re_formula="~C(arm, Treatment('ArmB'))",
                vc_formula={"item": "0 + C(item_id)"},
            ).fit(reml=True)
            b_rs = float(m2_rs.params[k_c])
            ci_rs = m2_rs.conf_int().loc[k_c]
            lines.append(
                f"- **Random-Slope Log-LMM Sensitivity (`log(TRE) ~ arm + (arm|case_id) + (1|item_id)`, 2-arm $N={len(d2_rs)}$)**: "
                f"Arm C vs Arm B = `{b_rs:+.4f}` (`GMR={math.exp(b_rs):.3f}`, 95% CI `[{math.exp(ci_rs[0]):.3f}, {math.exp(ci_rs[1]):.3f}]`, $p = {float(m2_rs.pvalues[k_c]):.6g}$)"
            )
        except Exception as rs_err:
            lines.append(f"- *Random-Slope Log-LMM failed to fit*: `{rs_err}`")

        m4_log = smf.mixedlm(
            "log_tre ~ C(arm, Treatment('Rigid'))",
            d4,
            groups=d4["case_id"],
            vc_formula={"item": "0 + C(item_id)"},
        ).fit(reml=True)
        k_cr = "C(arm, Treatment('Rigid'))[T.ArmC]"
        k_br = "C(arm, Treatment('Rigid'))[T.ArmB]"
        b_cr = float(m4_log.params[k_cr])
        ci_cr = m4_log.conf_int().loc[k_cr]
        b_br = float(m4_log.params[k_br])
        lines.append(
            f"- **Pre-specified Nested Log-LMM (4-arm vs Pure Rigid, $N={len(d4)}$)**: "
            f"Arm C vs Rigid = `{b_cr:+.4f}` (`GMR={math.exp(b_cr):.3f}`, 95% CI `[{math.exp(ci_cr[0]):.3f}, {math.exp(ci_cr[1]):.3f}]`, $p = {float(m4_log.pvalues[k_cr]):.6g}$); "
            f"Arm B vs Rigid = `{b_br:+.4f}` (`GMR={math.exp(b_br):.3f}`, $p = {float(m4_log.pvalues[k_br]):.6g}$)"
        )

        # Reference raw LMM (matched item random intercept)
        m3_raw = smf.mixedlm(
            "tre_um ~ C(arm, Treatment('ArmB'))",
            d3,
            groups=d3["case_id"],
            vc_formula={"item": "0 + C(item_id)"},
        ).fit(reml=True)
        lines.append(
            f"- *Sensitivity Paired Raw LMM (`tre_um ~ arm + (1|case_id) + (1|item_id)`, 3-arm $N={len(d3)}$)*: "
            f"Arm C vs Arm B = `{float(m3_raw.params[k_c]):+.2f} µm` ($p = {float(m3_raw.pvalues[k_c]):.6g}$), "
            f"Arm A vs Arm B = `{float(m3_raw.params[k_a]):+.2f} µm` ($p = {float(m3_raw.pvalues[k_a]):.6g}$)"
        )
    except Exception as e:
        lines.append(f"- LMM skipped ({e})")
    return lines


def build_case_summary(df_sub: pd.DataFrame, rt_map: dict) -> pd.DataFrame:
    """Compute per-case summary metrics for all 4 arms from a per-point dataframe."""
    case_rows = []
    for cid, grp in df_sub.groupby("case_id", sort=False):
        tgrp = str(grp["tumor_group"].iloc[0])
        n_pts = len(grp)
        for arm_lbl in ["Rigid", "ArmA", "ArmB", "ArmC"]:
            vals = grp[f"tre_{arm_lbl}_um"].to_numpy()
            case_rows.append({
                "case_id": cid,
                "tumor_group": tgrp,
                "n_gt_pts": n_pts,
                "arm": arm_lbl,
                "tre_med_um": round(float(np.median(vals)), 2),
                "tre_iqr_um": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 2),
                "tre_mean_um": round(float(np.mean(vals)), 2),
                "tre_p90_um": round(float(np.percentile(vals, 90)), 2),
                "tre_p95_um": round(float(np.percentile(vals, 95)), 2),
                "pct_le_15um": round(float(100.0 * np.mean(vals <= 15.0)), 1),
                "pct_le_30um": round(float(100.0 * np.mean(vals <= 30.0)), 1),
                "pct_le_50um": round(float(100.0 * np.mean(vals <= 50.0)), 1),
                "runtime_sec": rt_map.get((cid, arm_lbl), 0.0),
            })
    return pd.DataFrame(case_rows)


def safe_wilcoxon(xv: np.ndarray, yv: np.ndarray) -> float:
    """Two-sided paired Wilcoxon handling zero-difference or tied constant inputs safely."""
    if len(xv) < 1 or np.allclose(xv, yv):
        return 1.0
    _, pw = wilcoxon(xv, yv, alternative="two-sided")
    return float(pw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3 Warpy arms against physician 192-point GT CSV(s).")
    parser.add_argument("--rater-csvs", nargs="+", required=True, help="One or more exported GT CSV paths")
    parser.add_argument("--tag", default="rater1", help="Output filename prefix tag (default: rater1)")
    parser.add_argument(
        "--hc-thresh-um",
        type=float,
        default=30.0,
        help="Blind inter-rater median pairwise distance threshold in um for High-Confidence sensitivity subset (default: 30.0)",
    )
    parser.add_argument(
        "--min-raters",
        type=int,
        default=0,
        help="Minimum completed raters required per item (0=auto: k if k<=2, 2 if k==3, 3 if k>=4)",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output / benchmark directory override")
    parser.add_argument("--key-csv", type=Path, default=None, help="Case key CSV path override")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest JS path override")
    parser.add_argument("--fx-tol-px", type=float, default=1.0, help="Max allowed fx0/fy0 mismatch across raters in px")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    key_csv = Path(args.key_csv) if args.key_csv is not None else out_dir / KEY_CSV.name
    manifest_path = Path(args.manifest) if args.manifest is not None else MANIFEST_R1
    arm_dirs = {k: out_dir / v.name for k, v in ARM_DIRS.items()}

    if not key_csv.exists():
        raise FileNotFoundError(
            f"Case key CSV not found: {key_csv}. Provide --key-csv or --out-dir pointing to the benchmark data directory."
        )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path}. Provide --manifest pointing to manifest.js."
        )

    key_df = pd.read_csv(key_csv).set_index("item_id")
    manifest_map = load_manifest_items(manifest_path)
    raters = [load_rater_csv(Path(p)) for p in args.rater_csvs]
    rater_labels = [
        next(iter(r.values()))["rater_id"] if r else Path(p).stem
        for r, p in zip(raters, args.rater_csvs)
    ]

    # Consensus set: configurable minimum rater quorum
    all_item_ids = sorted(manifest_map.keys())
    if args.min_raters > 0:
        min_req = args.min_raters
    elif len(raters) <= 2:
        min_req = len(raters)
    elif len(raters) == 3:
        min_req = 2
    else:
        min_req = 3

    df_arm_a = pd.read_csv(out_dir / "armA_manual_timing_template.csv").set_index("case_id")
    df_auto = pd.read_csv(out_dir / "auto_run_summary.csv")
    rt_map = {}
    for cid in df_arm_a.index:
        rt_map[(cid, "ArmA")] = float(df_arm_a.loc[cid, "manual_time_sec"])
    for _, r in df_auto.iterrows():
        rt_map[(r["case_id"], "ArmB" if r["mode"] == "armb" else "ArmC")] = float(r["runtime_sec"])

    # Pre-load all 36 Warpy JSONs & landmark pools per case
    case_warpy = {}
    case_excl_lvl0 = {}
    for cid, grp in key_df.groupby("case_id"):
        fid = int(grp["fixed_entry_id"].iloc[0])
        mid = int(grp["moving_entry_id"].iloc[0])
        case_warpy[cid] = {arm: parse_warpy_json(adir / f"transform_{mid}_{fid}.json") for arm, adir in arm_dirs.items()}
        pts_list = []
        for arm, wobj in case_warpy[cid].items():
            if len(wobj["src_mm"]) > 4:
                pts_list.append(mm_to_lvl0_px(wobj["src_mm"][4:], wobj["t0"], forward=False))
        case_excl_lvl0[cid] = np.vstack(pts_list) if pts_list else np.zeros((0, 2), dtype=np.float64)

    pt_rows = []
    inter_rows = []

    for iid in all_item_ids:
        avail = [r[iid] for r in raters if iid in r]
        if len(avail) < min_req:
            continue
        krow = key_df.loc[iid]
        mitem = manifest_map[iid]
        cid = str(krow["case_id"])
        tgrp = str(krow["tumor_group"])
        px_f = float(mitem["px_um_f"])
        px_m = float(mitem["px_um_m"])

        fx0 = float(avail[0]["fx0"])
        fy0 = float(avail[0]["fy0"])
        for a in avail[1:]:
            if math.hypot(float(a["fx0"]) - fx0, float(a["fy0"]) - fy0) > args.fx_tol_px:
                raise ValueError(
                    f"Fixed coordinate mismatch across raters for {iid}: "
                    f"({fx0:.2f}, {fy0:.2f}) vs ({a['fx0']:.2f}, {a['fy0']:.2f}) exceeds --fx-tol-px={args.fx_tol_px}"
                )
        mx0_list = [a["mx0"] for a in avail]
        my0_list = [a["my0"] for a in avail]
        mx0_gt = float(np.median(mx0_list))
        my0_gt = float(np.median(my0_list))

        # Exact clicked point distance to union of Arm A/B/C landmarks
        excl0 = case_excl_lvl0[cid]
        if len(excl0) > 0:
            click_dist_um = float(np.min(np.hypot(excl0[:, 0] - fx0, excl0[:, 1] - fy0)) * px_f)
        else:
            click_dist_um = 9999.0

        # Pure Rigid prediction
        Mf = mitem["M_f2m_lvl0"]
        mx0_rig = Mf[0] * fx0 + Mf[1] * fy0 + Mf[2]
        my0_rig = Mf[3] * fx0 + Mf[4] * fy0 + Mf[5]
        tre_rig = math.hypot(mx0_rig - mx0_gt, my0_rig - my0_gt) * px_m

        spread_um = float("nan")
        if len(avail) >= 2:
            dists = []
            for i in range(len(avail)):
                for j in range(i + 1, len(avail)):
                    dists.append(math.hypot(avail[i]["mx0"] - avail[j]["mx0"], avail[i]["my0"] - avail[j]["my0"]) * px_m)
            spread_um = float(np.median(dists))
            dx_um_list = [(a["mx0"] - mx0_rig) * px_m for a in avail]
            dy_um_list = [(a["my0"] - my0_rig) * px_m for a in avail]
            ir_rec = {
                "item_id": iid,
                "case_id": cid,
                "tumor_group": tgrp,
                "n_raters": len(avail),
                "pairwise_mean_diff_um": float(np.mean(dists)),
                "pairwise_med_diff_um": spread_um,
                "mx0_list": mx0_list,
                "my0_list": my0_list,
                "dx_um_list": dx_um_list,
                "dy_um_list": dy_um_list,
            }
            if len(avail) == 2:
                ir_rec["dx_r1_um"] = round(float(dx_um_list[0]), 3)
                ir_rec["dy_r1_um"] = round(float(dy_um_list[0]), 3)
                ir_rec["dx_r2_um"] = round(float(dx_um_list[1]), 3)
                ir_rec["dy_r2_um"] = round(float(dy_um_list[1]), 3)
            inter_rows.append(ir_rec)

        rec = {
            "item_id": iid,
            "case_id": cid,
            "tumor_group": tgrp,
            "fx0": round(fx0, 2),
            "fy0": round(fy0, 2),
            "mx0_gt": round(mx0_gt, 2),
            "my0_gt": round(my0_gt, 2),
            "inter_rater_spread_um": round(spread_um, 3) if not math.isnan(spread_um) else np.nan,
            "click_dist_to_any_arm_um": round(click_dist_um, 1),
            "tre_Rigid_um": round(tre_rig, 3),
        }

        for arm in ["ArmA", "ArmB", "ArmC"]:
            wobj = case_warpy[cid][arm]
            pred = warp_points_fixed_to_moving_lvl(np.array([[fx0, fy0]], dtype=np.float64), 1.0, 1.0, wobj)[0]
            tre_um = math.hypot(float(pred[0]) - mx0_gt, float(pred[1]) - my0_gt) * px_m
            rec[f"tre_{arm}_um"] = round(tre_um, 3)

        pt_rows.append(rec)

    df_pt = pd.DataFrame(pt_rows)
    pt_csv = out_dir / f"stepB_{args.tag}_gt_per_point.csv"
    df_pt.to_csv(pt_csv, index=False, encoding="utf-8-sig")

    # Per-case summary (all 12 cases)
    df_case = build_case_summary(df_pt, rt_map)
    case_csv = out_dir / f"stepB_{args.tag}_gt_per_case.csv"
    df_case.to_csv(case_csv, index=False, encoding="utf-8-sig")

    # Statistical summary markdown
    piv = df_case.pivot(index="case_id", columns="arm")
    n_cases = len(piv)
    n_pts_tot = len(df_pt)
    min_click_dist = float(df_pt["click_dist_to_any_arm_um"].min())
    n_lt_100 = int((df_pt["click_dist_to_any_arm_um"] < 100.0).sum())

    lines = [
        f"# Step B: 医師独立 GT ({n_cases}症例 / {n_pts_tot}点, tag={args.tag}) 3群ベンチマーク統計レポート `[FACT: 実測]`",
        "",
        f"- **有効 GT 点数**: **{n_pts_tot}点**（全 {n_cases}/12 症例カバー、1症例あたり `{df_pt.groupby('case_id').size().min()}〜{df_pt.groupby('case_id').size().max()}` 点）",
        f"- **非リーク監査**: 実際にクリックされた Fixed GT 点と `A ∪ B ∪ C` 全ランドマークとの最短距離 最小 **`{min_click_dist:.1f} µm`**（`< 100 µm` 点数 = `{n_lt_100}/{n_pts_tot}`）",
        "",
    ]

    if inter_rows:
        df_ir = pd.DataFrame(inter_rows)
        ir_cols = [c for c in ["item_id", "case_id", "tumor_group", "n_raters", "pairwise_mean_diff_um", "pairwise_med_diff_um", "dx_r1_um", "dy_r1_um", "dx_r2_um", "dy_r2_um"] if c in df_ir.columns]
        ir_csv = out_dir / f"stepB_{args.tag}_inter_rater.csv"
        df_ir[ir_cols].to_csv(ir_csv, index=False, encoding="utf-8-sig")

        diff_vals = df_ir["pairwise_med_diff_um"].to_numpy()
        pct15 = 100.0 * np.mean(diff_vals <= 15.0)
        pct30 = 100.0 * np.mean(diff_vals <= 30.0)
        lines.append(f"## 0. 評価者間一致度（Inter-Rater Reliability, $N={len(df_ir)}$）")
        lines.append(
            f"- Rater 間 2D ユークリッド差: 中央値 **`{np.median(diff_vals):.2f} µm`** "
            f"(IQR `{np.percentile(diff_vals, 25):.2f}–{np.percentile(diff_vals, 75):.2f} µm`, "
            f"P90 `{np.percentile(diff_vals, 90):.2f} µm`, Max `{np.max(diff_vals):.2f} µm`)"
        )
        lines.append(f"- Rater 間一致率: `<= 15 µm` **`{pct15:.1f}%`**, `<= 30 µm` **`{pct30:.1f}%`**")
        if len(raters) >= 2:
            full_rows = [r for r in inter_rows if len(r["mx0_list"]) == len(raters)]
            if len(full_rows) >= 5:
                dx_mat = np.array([r["dx_um_list"] for r in full_rows])
                dy_mat = np.array([r["dy_um_list"] for r in full_rows])
                mx_mat = np.array([r["mx0_list"] for r in full_rows])
                my_mat = np.array([r["my0_list"] for r in full_rows])
                lines.append(f"- **Non-rigid displacement ICC(2,1) (単一評価者絶対一致, N_complete={len(full_rows)}, µm)**: dX=`{compute_icc_2_1(dx_mat):.5f}`, dY=`{compute_icc_2_1(dy_mat):.5f}`")
                lines.append(f"- **Non-rigid displacement ICC(2,{len(raters)}) (複数評価者平均/合議一致, N_complete={len(full_rows)}, µm)**: dX=`{compute_icc_2_k(dx_mat):.5f}`, dY=`{compute_icc_2_k(dy_mat):.5f}`")
                lines.append(f"- Whole-slide raw coordinate ICC(2,1): X=`{compute_icc_2_1(mx_mat):.5f}`, Y=`{compute_icc_2_1(my_mat):.5f}`")
                if len(raters) == 2:
                    ddx = dx_mat[:, 1] - dx_mat[:, 0]
                    ddy = dy_mat[:, 1] - dy_mat[:, 0]
                    bx, sx = float(np.mean(ddx)), float(np.std(ddx, ddof=1))
                    by, sy = float(np.mean(ddy)), float(np.std(ddy, ddof=1))
                    case_ids_full = [r["case_id"] for r in full_rows]
                    ba_df = pd.DataFrame({"case_id": case_ids_full, "ddx": ddx, "ddy": ddy})
                    c_ddx = ba_df.groupby("case_id")["ddx"].mean().to_numpy()
                    c_ddy = ba_df.groupby("case_id")["ddy"].mean().to_numpy()
                    cbx, csx = float(np.mean(c_ddx)), float(np.std(c_ddx, ddof=1)) if len(c_ddx) > 1 else float("nan")
                    cby, csy = float(np.mean(c_ddy)), float(np.std(c_ddy, ddof=1)) if len(c_ddy) > 1 else float("nan")
                    lines.append(
                        f"- **Bland-Altman (Pooled, {rater_labels[1]} - {rater_labels[0]}, µm)**: "
                        f"dX bias `{bx:+.2f} ± {sx:.2f}` (95% LoA `[{bx - 1.96*sx:+.2f}, {bx + 1.96*sx:+.2f}]`), "
                        f"dY bias `{by:+.2f} ± {sy:.2f}` (95% LoA `[{by - 1.96*sy:+.2f}, {by + 1.96*sy:+.2f}]`)"
                    )
                    lines.append(
                        f"- **Bland-Altman (Case-level mean, N={len(c_ddx)} cases, µm)**: "
                        f"dX bias `{cbx:+.2f} ± {csx:.2f}`, dY bias `{cby:+.2f} ± {csy:.2f}`"
                    )
        if len(raters) >= 3:
            lines.extend([
                "",
                "### 評価者ペア別 一致度マトリクス",
                "",
                "| Pair | Overlap N | 2D Diff Med [IQR] (µm) | `<= 30 µm` (%) | Non-rigid ICC(2,1) dX / dY |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ])
            for i in range(len(raters)):
                for j in range(i + 1, len(raters)):
                    common_ids = sorted(set(raters[i].keys()) & set(raters[j].keys()))
                    if len(common_ids) < 5:
                        continue
                    p_dists = []
                    p_dx = []
                    p_dy = []
                    for iid_p in common_ids:
                        mit_p = manifest_map[iid_p]
                        px_mp = float(mit_p["px_um_m"])
                        ri, rj = raters[i][iid_p], raters[j][iid_p]
                        p_dists.append(math.hypot(ri["mx0"] - rj["mx0"], ri["my0"] - rj["my0"]) * px_mp)
                        Mfp = mit_p["M_f2m_lvl0"]
                        mxr = Mfp[0] * ri["fx0"] + Mfp[1] * ri["fy0"] + Mfp[2]
                        myr = Mfp[3] * ri["fx0"] + Mfp[4] * ri["fy0"] + Mfp[5]
                        p_dx.append([(ri["mx0"] - mxr) * px_mp, (rj["mx0"] - mxr) * px_mp])
                        p_dy.append([(ri["my0"] - myr) * px_mp, (rj["my0"] - myr) * px_mp])
                    arr_d = np.array(p_dists)
                    icc_px = compute_icc_2_1(np.array(p_dx))
                    icc_py = compute_icc_2_1(np.array(p_dy))
                    lines.append(
                        f"| {rater_labels[i]} vs {rater_labels[j]} | {len(common_ids)} | "
                        f"{np.median(arr_d):.2f} [{np.percentile(arr_d, 25):.2f}–{np.percentile(arr_d, 75):.2f}] | "
                        f"{100.0*np.mean(arr_d <= 30.0):.1f}% | {icc_px:.4f} / {icc_py:.4f} |"
                    )
        lines.extend(["", "### Top-10 Rater 間最大乖離ポイント", ""])
        top10 = df_ir.sort_values("pairwise_med_diff_um", ascending=False).head(10)
        has_complete_r12 = (
            "dx_r1_um" in top10.columns
            and top10[["dx_r1_um", "dy_r1_um", "dx_r2_um", "dy_r2_um"]].notna().all().all()
        )
        if has_complete_r12:
            lines.extend([
                "| item_id | case_id | tumor_group | 2D Diff (µm) | dX R1 / R2 (µm) | dY R1 / R2 (µm) |",
                "| :--- | :--- | :--- | :---: | :---: | :---: |",
            ])
            for _, r in top10.iterrows():
                lines.append(
                    f"| {r['item_id']} | {r['case_id']} | {r['tumor_group']} | "
                    f"{r['pairwise_med_diff_um']:.2f} | {r['dx_r1_um']:+.1f} / {r['dx_r2_um']:+.1f} | {r['dy_r1_um']:+.1f} / {r['dy_r2_um']:+.1f} |"
                )
        else:
            lines.extend([
                "| item_id | case_id | tumor_group | n_raters | 2D Diff (µm) |",
                "| :--- | :--- | :--- | :---: | :---: |",
            ])
            for _, r in top10.iterrows():
                lines.append(f"| {r['item_id']} | {r['case_id']} | {r['tumor_group']} | {int(r['n_raters'])} | {r['pairwise_med_diff_um']:.2f} |")
        lines.append("")

    lines.extend([
        "## 1. 全症例レベル ($N=12$) & 全ランドマークプール ($N=" + str(n_pts_tot) + "$) 比較サマリ",
        "",
        "| Metric | Pure Rigid | Arm A (Manual) | Arm B (Baseline AI) | Arm C (Frozen Auto) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])

    def fmt_case_med(col: str, arm_n: str, dec: int = 2) -> str:
        s = piv[col][arm_n]
        return f"{s.median():.{dec}f} [{s.quantile(0.25):.{dec}f}–{s.quantile(0.75):.{dec}f}]"

    def fmt_pool_med(arm_n: str, dec: int = 2) -> str:
        s = df_pt[f"tre_{arm_n}_um"]
        return f"{s.median():.{dec}f} [{s.quantile(0.25):.{dec}f}–{s.quantile(0.75):.{dec}f}]"

    for col, lbl, dec in [
        ("tre_med_um", f"Case-level TRE 中央値 [IQR] (µm, N={n_cases})", 2),
        ("tre_p90_um", f"Case-level TRE P90 [IQR] (µm, N={n_cases})", 2),
        ("pct_le_30um", "30 µm 以内達成率 (%, Case-level 中央値)", 1),
        ("pct_le_15um", "15 µm 以内達成率 (%, Case-level 中央値)", 1),
    ]:
        lines.append(
            f"| {lbl} | {fmt_case_med(col, 'Rigid', dec)} | {fmt_case_med(col, 'ArmA', dec)} | {fmt_case_med(col, 'ArmB', dec)} | {fmt_case_med(col, 'ArmC', dec)} |"
        )

    lines.append(
        f"| Pooled TRE 中央値 [IQR] (µm, N={n_pts_tot}) | {fmt_pool_med('Rigid')} | {fmt_pool_med('ArmA')} | {fmt_pool_med('ArmB')} | {fmt_pool_med('ArmC')} |"
    )
    lines.append(
        "| Pooled TRE Mean ± SD (µm) | "
        + " | ".join(
            f"{df_pt[f'tre_{a}_um'].mean():.2f} ± {df_pt[f'tre_{a}_um'].std():.2f}"
            for a in ["Rigid", "ArmA", "ArmB", "ArmC"]
        )
        + " |"
    )
    lines.append(
        "| Pooled TRE P90 / P95 (µm) | "
        + " | ".join(
            f"{np.percentile(df_pt[f'tre_{a}_um'], 90):.2f} / {np.percentile(df_pt[f'tre_{a}_um'], 95):.2f}"
            for a in ["Rigid", "ArmA", "ArmB", "ArmC"]
        )
        + " |"
    )
    lines.append(
        "| Pooled `<= 30 µm` 達成率 (%) | "
        + " | ".join(
            f"{100.0 * np.mean(df_pt[f'tre_{a}_um'] <= 30.0):.1f}%"
            for a in ["Rigid", "ArmA", "ArmB", "ArmC"]
        )
        + " |"
    )

    lines.extend(["", "## 2. ノンパラメトリック統計検定（Arm A vs B vs C, Case-level $N=" + str(n_cases) + "$）", ""])
    pairs = [("ArmC", "ArmB"), ("ArmC", "ArmA"), ("ArmB", "ArmA")]
    for metric, m_lbl in [
        ("tre_med_um", "Case-level TRE 中央値 (µm)"),
        ("tre_p90_um", "Case-level TRE P90 (µm)"),
        ("pct_le_30um", "Case-level 30 µm 以内達成率 (%)"),
    ]:
        a = piv[metric]["ArmA"].to_numpy()
        b = piv[metric]["ArmB"].to_numpy()
        c = piv[metric]["ArmC"].to_numpy()
        stat, p_fried = friedmanchisquare(a, b, c)
        p_raw, diffs = [], []
        for xn, yn in pairs:
            xv, yv = piv[metric][xn].to_numpy(), piv[metric][yn].to_numpy()
            if np.allclose(xv, yv):
                p_raw.append(1.0)
            else:
                _, pw = wilcoxon(xv, yv, alternative="two-sided")
                p_raw.append(float(pw))
            diffs.append(bootstrap_median_diff_ci(xv, yv))
        p_adj = holm_bonferroni(p_raw)
        lines.append(f"### {m_lbl} (3-Arm Friedman)")
        lines.append(f"- Friedman test (3-arm): $\\chi^2 = {stat:.3f}$, $p = {p_fried:.6f}$")
        for (xn, yn), pr, pa, (md, lo, hi) in zip(pairs, p_raw, p_adj, diffs):
            lines.append(f"  - **{xn} - {yn}**: median diff = `{md:+.3f}` (95% CI `[{lo:+.3f}, {hi:+.3f}]`), raw $p = {pr:.5f}$, Holm(3) $p = {pa:.5f}$")

        # 4-arm Friedman + 6-pair Holm including Pure Rigid
        r_vec = piv[metric]["Rigid"].to_numpy()
        stat4, p_fried4 = friedmanchisquare(r_vec, a, b, c)
        pairs4 = [("ArmC", "ArmB"), ("ArmC", "Rigid"), ("ArmC", "ArmA"), ("ArmB", "Rigid"), ("ArmB", "ArmA"), ("Rigid", "ArmA")]
        p_raw4, diffs4 = [], []
        for xn, yn in pairs4:
            xv, yv = piv[metric][xn].to_numpy(), piv[metric][yn].to_numpy()
            p_raw4.append(safe_wilcoxon(xv, yv))
            diffs4.append(bootstrap_median_diff_ci(xv, yv))
        p_adj4 = holm_bonferroni(p_raw4)
        lines.append(f"- Friedman test (4-arm incl. Rigid): $\\chi^2 = {stat4:.3f}$, $p = {p_fried4:.6f}$")
        for (xn, yn), pr, pa, (md, lo, hi) in zip(pairs4, p_raw4, p_adj4, diffs4):
            lines.append(f"  - 4-arm **{xn} - {yn}**: median diff = `{md:+.3f}` (95% CI `[{lo:+.3f}, {hi:+.3f}]`), raw $p = {pr:.5f}$, Holm(6) $p = {pa:.5f}$")
        lines.append("")

    # Pooled landmark-level paired Wilcoxon (exploratory, case-cluster bootstrap CI + Holm) & sensitivity on >=100um points + LMM
    lines.append(f"## 3. 全ランドマーク単位ペア比較 ($N={n_pts_tot}$, 探索的・Case-Cluster Bootstrap CI) ＆ 非リーク感度分析")
    pool_pairs = [("ArmC", "ArmB"), ("ArmC", "ArmA"), ("ArmB", "ArmA"), ("ArmC", "Rigid"), ("ArmB", "Rigid")]
    pool_p_raw = []
    pool_ci = []
    case_groups_pt = df_pt["case_id"].to_numpy()
    for xn, yn in pool_pairs:
        xv, yv = df_pt[f"tre_{xn}_um"].to_numpy(), df_pt[f"tre_{yn}_um"].to_numpy()
        pool_p_raw.append(safe_wilcoxon(xv, yv))
        pool_ci.append(bootstrap_median_diff_ci(xv, yv, groups=case_groups_pt))
    pool_p_adj = holm_bonferroni(pool_p_raw)
    for (xn, yn), pw_pool, pa_pool, (md, lo, hi) in zip(pool_pairs, pool_p_raw, pool_p_adj, pool_ci):
        lines.append(
            f"- **{xn} vs {yn}** (Pooled $N={n_pts_tot}$): median paired diff = `{md:+.2f} µm` "
            f"(case-cluster 95% CI `[{lo:+.2f}, {hi:+.2f}]`), raw Wilcoxon $p = {pw_pool:.6g}$, Holm({len(pool_pairs)}) $p = {pa_pool:.6g}$"
        )

    if n_lt_100 > 0:
        sub_leak = df_pt[df_pt["click_dist_to_any_arm_um"] >= 100.0]
        lines.append(f"- **Strictly `>= 100 µm` subset ($N={len(sub_leak)}$)**: Arm A `{sub_leak['tre_ArmA_um'].median():.2f}` / Arm B `{sub_leak['tre_ArmB_um'].median():.2f}` / Arm C `{sub_leak['tre_ArmC_um'].median():.2f} µm`")

    lines.extend(format_warp_strat_block(df_pt))
    lines.extend(format_lmm_block(df_pt, f"線形混合効果モデル (Primary LMM, N={len(df_pt)} landmarks)"))

    next_sec_num = 4
    if len(raters) >= 2:
        df_hc_elig = df_pt[df_pt["inter_rater_spread_um"].notna()].copy()
        n_single_rater = int(len(df_pt) - len(df_hc_elig))
        df_hc = df_hc_elig[df_hc_elig["inter_rater_spread_um"] <= args.hc_thresh_um].copy()
        if len(df_hc) >= 10:
            hc_tag = int(round(args.hc_thresh_um))
            hc_pt_csv = out_dir / f"stepB_{args.tag}_gt_hc{hc_tag}um_per_point.csv"
            df_hc.to_csv(hc_pt_csv, index=False, encoding="utf-8-sig")
            df_hc_case = build_case_summary(df_hc, rt_map)
            hc_case_csv = out_dir / f"stepB_{args.tag}_gt_hc{hc_tag}um_per_case.csv"
            df_hc_case.to_csv(hc_case_csv, index=False, encoding="utf-8-sig")

            piv_hc = df_hc_case.pivot(index="case_id", columns="arm")
            n_hc_cases = len(piv_hc)
            n_hc_pts = len(df_hc)
            n_elig_pts = len(df_hc_elig)
            n_excl_pts = n_elig_pts - n_hc_pts
            pts_per_case_hc = df_hc.groupby("case_id").size()

            lines.extend([
                "",
                f"## 4. 盲検評価者間一致 高信頼サブセット感度分析（High-Confidence Consensus: 評価者間中央値差 `<= {args.hc_thresh_um:.0f} µm`）",
                "",
                f"- **盲検フィルタ結果**: 残存 **{n_hc_pts}/{n_elig_pts}点 (`{100.0*n_hc_pts/n_elig_pts:.1f}%`)**、除外（乖離 `>{args.hc_thresh_um:.0f} µm`）**{n_excl_pts}点**、単独評価（一致度算出不可）**{n_single_rater}点**、残存症例 **{n_hc_cases}/12 症例**（`{pts_per_case_hc.min()}〜{pts_per_case_hc.max()}` 点/症例）",
                "",
                "| Metric | Pure Rigid | Arm A (Manual) | Arm B (Baseline AI) | Arm C (Frozen Auto) |",
                "| :--- | :--- | :--- | :--- | :--- |",
                f"| Case-level TRE 中央値 [IQR] (µm, N={n_hc_cases}) | " + " | ".join(f"{piv_hc['tre_med_um'][a].median():.2f} [{piv_hc['tre_med_um'][a].quantile(0.25):.2f}–{piv_hc['tre_med_um'][a].quantile(0.75):.2f}]" for a in ["Rigid", "ArmA", "ArmB", "ArmC"]) + " |",
                f"| Pooled TRE 中央値 [IQR] (µm, N={n_hc_pts}) | " + " | ".join(f"{df_hc[f'tre_{a}_um'].median():.2f} [{df_hc[f'tre_{a}_um'].quantile(0.25):.2f}–{df_hc[f'tre_{a}_um'].quantile(0.75):.2f}]" for a in ["Rigid", "ArmA", "ArmB", "ArmC"]) + " |",
                "| Pooled TRE P90 / P95 (µm) | " + " | ".join(f"{np.percentile(df_hc[f'tre_{a}_um'], 90):.2f} / {np.percentile(df_hc[f'tre_{a}_um'], 95):.2f}" for a in ["Rigid", "ArmA", "ArmB", "ArmC"]) + " |",
                "| Pooled `<= 30 µm` 達成率 (%) | " + " | ".join(f"{100.0 * np.mean(df_hc[f'tre_{a}_um'] <= 30.0):.1f}%" for a in ["Rigid", "ArmA", "ArmB", "ArmC"]) + " |",
                "",
            ])

            lines.append(f"### High-Confidence ペア比較 ($N={n_hc_pts}$ 点, 探索的・Case-Cluster Bootstrap CI)")
            hc_pairs = [("ArmC", "ArmB"), ("ArmC", "ArmA"), ("ArmC", "Rigid")]
            hc_p_raw, hc_ci = [], []
            hc_groups = df_hc["case_id"].to_numpy()
            for xn, yn in hc_pairs:
                xv, yv = df_hc[f"tre_{xn}_um"].to_numpy(), df_hc[f"tre_{yn}_um"].to_numpy()
                hc_p_raw.append(safe_wilcoxon(xv, yv))
                hc_ci.append(bootstrap_median_diff_ci(xv, yv, groups=hc_groups))
            hc_p_adj = holm_bonferroni(hc_p_raw)
            for (xn, yn), pw_hc, pa_hc, (md, lo, hi) in zip(hc_pairs, hc_p_raw, hc_p_adj, hc_ci):
                lines.append(
                    f"- **{xn} vs {yn}**: median paired diff = `{md:+.2f} µm` "
                    f"(case-cluster 95% CI `[{lo:+.2f}, {hi:+.2f}]`), raw Wilcoxon $p = {pw_hc:.6g}$, Holm({len(hc_pairs)}) $p = {pa_hc:.6g}$"
                )

            lines.extend(format_lmm_block(df_hc, f"High-Confidence LMM (N={len(df_hc)} landmarks)"))

            if n_hc_cases >= 5:
                a_hc = piv_hc["tre_med_um"]["ArmA"].to_numpy()
                b_hc = piv_hc["tre_med_um"]["ArmB"].to_numpy()
                c_hc = piv_hc["tre_med_um"]["ArmC"].to_numpy()
                stat_hc, p_fried_hc = friedmanchisquare(a_hc, b_hc, c_hc)
                p_raw_hc, diffs_hc = [], []
                for xn, yn in pairs:
                    xv, yv = piv_hc["tre_med_um"][xn].to_numpy(), piv_hc["tre_med_um"][yn].to_numpy()
                    p_raw_hc.append(safe_wilcoxon(xv, yv))
                    diffs_hc.append(bootstrap_median_diff_ci(xv, yv))
                p_adj_hc = holm_bonferroni(p_raw_hc)
                lines.append(f"- **Case-level Friedman (N={n_hc_cases})**: $\\chi^2 = {stat_hc:.3f}$, $p = {p_fried_hc:.6f}$")
                for (xn, yn), pr, pa, (md, lo, hi) in zip(pairs, p_raw_hc, p_adj_hc, diffs_hc):
                    lines.append(f"  - {xn} - {yn}: median diff = `{md:+.3f}` (95% CI `[{lo:+.3f}, {hi:+.3f}]`), raw $p = {pr:.5f}$, Holm $p = {pa:.5f}$")

            lines.extend(format_warp_strat_block(df_hc))

            lines.extend([
                "",
                "### 盲検一致閾値別 感度スイープ（単調性チェック）",
                "",
                "| フィルタ条件 | 点数 (症例) | Rigid Med | Arm A Med | Arm B Med | **Arm C Med** | Arm C `<=30 µm` | Pooled `C vs B` $p$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for th, th_lbl in [(9999.0, "All (除外なし)"), (50.0, "`<= 50 µm`"), (30.0, "`<= 30 µm`"), (20.0, "`<= 20 µm`")]:
                sub_s = df_pt[df_pt["inter_rater_spread_um"] <= th] if th < 1000.0 else df_pt
                if len(sub_s) < 5:
                    continue
                p_cb_s = safe_wilcoxon(sub_s["tre_ArmC_um"].to_numpy(), sub_s["tre_ArmB_um"].to_numpy())
                lines.append(
                    f"| {th_lbl} | {len(sub_s)} ({sub_s['case_id'].nunique()}) | "
                    f"{sub_s['tre_Rigid_um'].median():.2f} | {sub_s['tre_ArmA_um'].median():.2f} | "
                    f"{sub_s['tre_ArmB_um'].median():.2f} | **{sub_s['tre_ArmC_um'].median():.2f}** | "
                    f"{100.0 * np.mean(sub_s['tre_ArmC_um'] <= 30.0):.1f}% | {p_cb_s:.5g} |"
                )
            next_sec_num = 5

    lines.extend(["", f"## {next_sec_num}. 腫瘍群別 & 症例別内訳", "", "| Case | Tumor | n_pts | Rigid Med (µm) | Arm A Med (µm) | Arm B Med (µm) | Arm C Med (µm) | Arm B <=30µm | Arm C <=30µm |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for cid in key_df["case_id"].drop_duplicates():
        sub_df = df_case[df_case["case_id"] == cid]
        if sub_df.empty:
            tgrp = str(key_df.loc[key_df["case_id"] == cid, "tumor_group"].iloc[0])
            lines.append(f"| {cid} | {tgrp} | 0 | - | - | - | - | - | - |")
            continue
        sub = sub_df.set_index("arm")
        lines.append(
            f"| {cid} | {sub.loc['ArmC','tumor_group']} | {int(sub.loc['ArmC','n_gt_pts'])} | "
            f"{sub.loc['Rigid','tre_med_um']:.2f} | {sub.loc['ArmA','tre_med_um']:.2f} | "
            f"{sub.loc['ArmB','tre_med_um']:.2f} | {sub.loc['ArmC','tre_med_um']:.2f} | "
            f"{sub.loc['ArmB','pct_le_30um']:.1f}% | {sub.loc['ArmC','pct_le_30um']:.1f}% |"
        )

    md_path = out_dir / f"stepB_{args.tag}_gt_stats_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved GT stats summary: {md_path}")

    # 3-panel publication-style summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
    arm_names = ["Rigid", "ArmA", "ArmB", "ArmC"]
    arm_lbls = ["Pure Rigid", "Arm A\n(Manual)", "Arm B\n(Baseline AI)", "Arm C\n(Frozen Auto)"]
    cols = ["#7f8c8d", "#4C72B0", "#DD8452", "#55A868"]

    # Panel A: Case-level Paired Median TRE
    ax = axes[0]
    mat = piv["tre_med_um"][arm_names].to_numpy()
    for row in mat:
        ax.plot([0, 1, 2, 3], row, color="#CCCCCC", linewidth=0.9, alpha=0.8, zorder=1)
    bp = ax.boxplot([mat[:, i] for i in range(4)], positions=[0, 1, 2, 3], widths=0.5, patch_artist=True, showfliers=False, zorder=2)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for i in range(4):
        ax.scatter(np.full(len(mat), i), mat[:, i], color=cols[i], edgecolor="black", linewidth=0.5, s=34, zorder=3)
    ax.axhline(30.0, color="#ef4444", linestyle="--", linewidth=1.1, label="30 µm paracrine threshold")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(arm_lbls, fontsize=9)
    ax.set_ylabel("Case-level Median GT TRE (µm)")
    ax.set_title(f"A. Anatomical GT TRE (N={n_cases} cases)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: Empirical CDF of Pooled Landmark TRE
    ax2 = axes[1]
    for aname, albl, col in zip(arm_names, ["Pure Rigid", "Arm A (Manual)", "Arm B (Baseline)", "Arm C (Frozen)"], cols):
        vals = np.sort(df_pt[f"tre_{aname}_um"].to_numpy())
        y = np.arange(1, len(vals) + 1) / len(vals) * 100.0
        ax2.plot(vals, y, label=f"{albl} (med={np.median(vals):.1f} µm)", color=col, linewidth=2.0)
    ax2.axvline(30.0, color="#ef4444", linestyle="--", linewidth=1.2, label="30 µm")
    ax2.set_xlim(0, min(140.0, float(np.percentile(df_pt["tre_Rigid_um"], 96))))
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("Landmark TRE (µm)")
    ax2.set_ylabel("Cumulative Landmarks (%)")
    ax2.set_title(f"B. Cumulative Accuracy (N={n_pts_tot} landmarks)")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Panel C: Speed vs Accuracy Pareto (Arm A, B, C)
    ax3 = axes[2]
    for aname, albl, col in zip(["ArmA", "ArmB", "ArmC"], ["Arm A (Manual)", "Arm B (Baseline AI)", "Arm C (Frozen Auto)"], cols[1:]):
        xs = piv["runtime_sec"][aname].to_numpy()
        ys = piv["tre_med_um"][aname].to_numpy()
        ax3.scatter(xs, ys, color=col, alpha=0.75, s=42, edgecolor="black", linewidth=0.5, label=albl)
        ax3.scatter([np.median(xs)], [np.median(ys)], color=col, s=160, marker="D", edgecolor="black", linewidth=1.2)
    ax3.set_xscale("log")
    ax3.axhline(30.0, color="#ef4444", linestyle="--", linewidth=1.0)
    ax3.set_xlabel("End-to-End Runtime (sec, log scale)")
    ax3.set_ylabel("Case-level Median GT TRE (µm)")
    ax3.set_title("C. Accuracy vs. Speed Pareto (Diamonds = Median)")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = out_dir / f"fig_stepB_{args.tag}_gt{n_pts_tot}_3arm.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_path}")

    # Warp-stratified 2-panel figure (Low-Warp vs High-Warp)
    fig_w, (wa1, wa2) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=180)
    rig_v = df_pt["tre_Rigid_um"].to_numpy()
    armc_v = df_pt["tre_ArmC_um"].to_numpy()
    gain_v = rig_v - armc_v
    hw_mask = rig_v > 30.0
    lw_mask = ~hw_mask
    wa1.scatter(rig_v[lw_mask], gain_v[lw_mask], color="#4C72B0", alpha=0.65, s=30, edgecolor="black", linewidth=0.4, label=f"Low-Warp Rigid <= 30 µm (n={int(lw_mask.sum())})")
    wa1.scatter(rig_v[hw_mask], gain_v[hw_mask], color="#55A868", alpha=0.75, s=34, edgecolor="black", linewidth=0.4, label=f"High-Warp Rigid > 30 µm (n={int(hw_mask.sum())})")
    wa1.axhline(0.0, color="#333333", linestyle="-", linewidth=1.0)
    wa1.axvline(30.0, color="#ef4444", linestyle="--", linewidth=1.1, label="30 µm threshold")
    wa1.set_xlabel("Pure Rigid TRE (µm) [Severity of Tissue Distortion]")
    wa1.set_ylabel("Arm C Improvement vs. Pure Rigid (µm)")
    wa1.set_title(f"A. Distortion-Dependent Rescue (N={n_pts_tot} landmarks)")
    wa1.legend(fontsize=8, loc="upper left")
    wa1.grid(True, linestyle="--", alpha=0.4)

    # Panel B: Grouped boxplots by Low-Warp vs High-Warp across all 4 arms
    positions_lw = [0.0, 0.8, 1.6, 2.4]
    positions_hw = [3.8, 4.6, 5.4, 6.2]
    for mask_s, pos_s in [(lw_mask, positions_lw), (hw_mask, positions_hw)]:
        sub_s = df_pt[mask_s]
        if len(sub_s) == 0:
            continue
        data_s = [sub_s[f"tre_{an}_um"].to_numpy() for an in arm_names]
        bp_s = wa2.boxplot(data_s, positions=pos_s, widths=0.58, patch_artist=True, showfliers=False)
        for patch, col in zip(bp_s["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        for i_s, vals_s in enumerate(data_s):
            wa2.scatter(np.full(len(vals_s), pos_s[i_s]), vals_s, color=cols[i_s], s=10, alpha=0.35, zorder=2)

    from matplotlib.patches import Patch
    wa2.axhline(30.0, color="#ef4444", linestyle="--", linewidth=1.1)
    wa2.axvline(3.1, color="#888888", linestyle=":", linewidth=1.0)
    wa2.set_xticks([1.2, 5.0])
    wa2.set_xticklabels([f"Low-Warp\n(Rigid <= 30 µm, n={int(lw_mask.sum())})", f"High-Warp\n(Rigid > 30 µm, n={int(hw_mask.sum())})"], fontsize=9)
    wa2.set_ylabel("Landmark GT TRE (µm)")
    wa2.set_ylim(0, min(180.0, float(np.percentile(df_pt["tre_ArmA_um"], 96)) * 1.08))
    wa2.set_title("B. Stratified Accuracy: High-Warp Rescue vs. Low-Warp Safety")
    wa2.legend(handles=[Patch(facecolor=c, alpha=0.65, label=l) for c, l in zip(cols, ["Pure Rigid", "Arm A (Manual)", "Arm B (Baseline)", "Arm C (Frozen)"])], fontsize=8, loc="upper left")
    wa2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    wfig_path = out_dir / f"fig_stepB_{args.tag}_warp_stratified.png"
    fig_w.savefig(wfig_path, bbox_inches="tight")
    plt.close(fig_w)
    print(f"Saved warp-stratified figure: {wfig_path}")


if __name__ == "__main__":
    main()
