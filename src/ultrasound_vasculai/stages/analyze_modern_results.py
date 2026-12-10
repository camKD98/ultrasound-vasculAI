#!/usr/bin/env python3
"""Compare segmentation-derived relative diameter changes with manual measurements.

The analysis intentionally uses within-video percentage deviation rather than
absolute diameter, matching the legacy validation logic. It does not calibrate
pixels to millimetres and does not treat the segmentation output as validated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

CORE_VIDEOS = [
    ("Day_1_7-28rpm_20231128165804", "7-28rpm"),
    ("Day_2_nitroglycerine_20231129173323", "nitroglycerin"),
    ("Day_2_4.46microm_epctcn_20240814111722", "epicatechin"),
]


def pct_dev(x: pd.Series) -> pd.Series:
    return (x / x.mean() - 1.0) * 100.0


def empty_manual() -> pd.DataFrame:
    cols = ["video", "condition", "slice_1based", "manual_length_mean",
            "manual_length_sd", "manual_replicates", "manual_pct_dev"]
    df = pd.DataFrame(columns=cols)
    # Keep numeric dtypes even when no validation measurements are bundled;
    # downstream code applies np.isfinite to these columns after a left merge.
    for col in ["manual_length_mean", "manual_length_sd", "manual_replicates", "manual_pct_dev"]:
        df[col] = df[col].astype(float)
    return df


def load_manual(repo: Path) -> pd.DataFrame:
    rows = []
    for stem, condition in CORE_VIDEOS:
        path = repo / "data/source_snapshot/manual_measurements/by_common" / condition / f"{stem}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        grouped = df.groupby("Slice", as_index=False).agg(
            manual_length_mean=("Length", "mean"),
            manual_length_sd=("Length", "std"),
            manual_replicates=("Length", "count"),
        )
        grouped["video"] = stem
        grouped["condition"] = condition
        grouped["slice_1based"] = grouped["Slice"].astype(int)
        rows.append(grouped[["video", "condition", "slice_1based", "manual_length_mean", "manual_length_sd", "manual_replicates"]])
    if not rows:
        return empty_manual()
    manual = pd.concat(rows, ignore_index=True)
    manual["manual_pct_dev"] = manual.groupby("video")["manual_length_mean"].transform(pct_dev)
    return manual


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(pearsonr(a[ok], b[ok])[0])


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok])[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    outdir = args.output_dir or repo / "modern_prototype" / "results"
    outdir.mkdir(parents=True, exist_ok=True)

    seg = pd.concat([pd.read_csv(p) for p in args.results], ignore_index=True)
    manual = load_manual(repo)
    paired = seg.merge(manual, on=["video", "condition", "slice_1based"], how="left", validate="many_to_one")
    paired = paired.sort_values(["model", "prompt_mode", "video", "slice_1based"])

    measurement_cols = ["diameter_px", "profile_median_width_px"]
    for col in measurement_cols:
        paired[f"seg_pct_dev__{col}"] = paired.groupby(["model", "prompt_mode", "video"])[col].transform(pct_dev)
    paired.to_csv(outdir / "modern_paired_measurements.csv", index=False)

    rows = []
    for (model, mode, video), g in paired.groupby(["model", "prompt_mode", "video"]):
        for measurement_col in measurement_cols:
            pct_col = f"seg_pct_dev__{measurement_col}"
            valid = g[np.isfinite(g[measurement_col]) & np.isfinite(g.manual_pct_dev)].copy()
            sp = valid[pct_col].to_numpy(float)
            mp = valid["manual_pct_dev"].to_numpy(float)
            delta_s = np.diff(sp)
            delta_m = np.diff(mp)
            nonzero = (np.abs(delta_s) > 1e-9) & (np.abs(delta_m) > 1e-9)
            rows.append({
                "model": model,
                "prompt_mode": mode,
                "measurement_column": measurement_col,
                "video": video,
                "condition": g.iloc[0].condition,
                "n_total": len(g),
                "n_valid": len(valid),
                "n_errors": int((g.error.fillna("") != "").sum()),
                "empty_or_zero_area": int((g.area_post_px.fillna(0) <= 0).sum()),
                "pearson_pct_dev": safe_pearson(sp, mp),
                "spearman_pct_dev": safe_spearman(sp, mp),
                "mae_pct_dev_pp": float(np.mean(np.abs(sp - mp))) if len(valid) else np.nan,
                "median_abs_pct_dev_error_pp": float(np.median(np.abs(sp - mp))) if len(valid) else np.nan,
                "delta_change_pearson": safe_pearson(delta_s, delta_m),
                "delta_sign_agreement": float(np.mean(np.sign(delta_s[nonzero]) == np.sign(delta_m[nonzero]))) if nonzero.any() else np.nan,
                "segmentation_diameter_median_px": float(valid[measurement_col].median()) if len(valid) else np.nan,
                "segmentation_diameter_iqr_px": float(valid[measurement_col].quantile(0.75) - valid[measurement_col].quantile(0.25)) if len(valid) else np.nan,
                "mask_area_median_px": float(valid.area_post_px.median()) if len(valid) else np.nan,
                "score_median": float(valid.score.median()) if len(valid) else np.nan,
                "manual_pct_dev_range_pp": float(np.nanmax(mp) - np.nanmin(mp)) if len(valid) else np.nan,
                "segmentation_pct_dev_range_pp": float(np.nanmax(sp) - np.nanmin(sp)) if len(valid) else np.nan,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "modern_validation_summary.csv", index=False)

    # Cluster means reduce single-frame/segmentation jitter but leave only 4-7
    # points per video, so they are a secondary descriptive analysis.
    cluster_rows = []
    for (model, mode, video), g in paired.groupby(["model", "prompt_mode", "video"]):
        for measurement_col in measurement_cols:
            pct_col = f"seg_pct_dev__{measurement_col}"
            c = g.groupby("cluster_id").agg(
                seg=(pct_col, "mean"),
                man=("manual_pct_dev", "mean"),
                n=("frame_idx", "count"),
            ).dropna()
            if len(c) >= 3 and c.seg.std() and c.man.std():
                pr = float(pearsonr(c.seg, c.man)[0])
                sr = float(spearmanr(c.seg, c.man)[0])
            else:
                pr = sr = np.nan
            cluster_rows.append({
                "model": model,
                "prompt_mode": mode,
                "measurement_column": measurement_col,
                "video": video,
                "condition": g.iloc[0].condition,
                "n_clusters": len(c),
                "cluster_pearson_pct_dev": pr,
                "cluster_spearman_pct_dev": sr,
                "cluster_mae_pct_dev_pp": float(np.mean(np.abs(c.seg - c.man))) if len(c) else np.nan,
                "cluster_segmentation_range_pp": float(c.seg.max() - c.seg.min()) if len(c) else np.nan,
                "cluster_manual_range_pp": float(c.man.max() - c.man.min()) if len(c) else np.nan,
            })
    pd.DataFrame(cluster_rows).to_csv(outdir / "modern_cluster_summary.csv", index=False)

    # Figure: one row per video, box-prompt results for each model if present.
    box = paired[paired.prompt_mode == "box"].copy()
    models = sorted(box.model.unique())
    if len(box) and models:
        videos = [v for v, _ in CORE_VIDEOS]
        fig, axes = plt.subplots(len(videos), 1, figsize=(11, 3.4 * len(videos)), sharex=False)
        if len(videos) == 1:
            axes = [axes]
        colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(models) + 1)))
        for ax, video in zip(axes, videos):
            vm = manual[manual.video == video].sort_values("slice_1based")
            ax.plot(vm.slice_1based, vm.manual_pct_dev, "ko-", lw=2, label="manual")
            for i, model in enumerate(models):
                g = box[(box.video == video) & (box.model == model)].sort_values("slice_1based")
                if len(g):
                    ax.plot(g.slice_1based, g["seg_pct_dev__profile_median_width_px"], "o--", color=colors[i], alpha=0.85, label=model)
            ax.axhline(0, color="0.7", lw=0.8)
            ax.set_title(video)
            ax.set_ylabel("within-video deviation (%)")
            ax.grid(alpha=0.25)
        axes[-1].set_xlabel("manual Fiji slice (1-based frame)")
        axes[0].legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "fig_modern_box_prompt_relative_change.png", dpi=180)
        plt.close(fig)

    print(f"wrote outputs in {outdir}")
    print(summary.sort_values(["prompt_mode", "model", "video"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
