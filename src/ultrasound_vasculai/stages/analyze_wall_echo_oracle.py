#!/usr/bin/env python3
"""Oracle-localised wall-echo measurement feasibility test.

This uses the manual annotation endpoints as approximate wall-midpoint
positions, then asks whether the ultrasound intensity profile contains the
expected bright–dark–bright wall complex around each endpoint. It is an
upper-bound feasibility test of the measurement rule, not an automated tracker.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", default="modern_prototype/results/manual_annotation_validation/manual_annotations.csv")
    p.add_argument("--frame-root", default="./frames")
    p.add_argument("--output-dir", default="modern_prototype/results/wall_echo_oracle")
    p.add_argument("--extension-px", type=float, default=22.0)
    p.add_argument("--oversample", type=float, default=6.0)
    p.add_argument("--smooth-sigma-samples", type=float, default=1.0)
    p.add_argument("--search-radius-px", type=float, default=9.0)
    p.add_argument("--min-wall-separation-px", type=float, default=4.0)
    p.add_argument("--max-wall-separation-px", type=float, default=18.0)
    return p.parse_args()


def sample_profile(image, x1, y1, x2, y2, extension_px, oversample, smooth_sigma):
    length = float(np.hypot(x2 - x1, y2 - y1))
    ux = (x2 - x1) / length
    uy = (y2 - y1) / length
    ts = np.linspace(-extension_px, length + extension_px, int((length + 2 * extension_px) * oversample) + 1)
    vals = map_coordinates(image, [y1 + uy * ts, x1 + ux * ts], order=1, mode="nearest")
    return ts, gaussian_filter1d(vals, smooth_sigma), length


def detect_wall_midpoint(ts, intensity, centre, search_radius, min_sep, max_sep):
    dynamic = max(float(intensity.max() - intensity.min()), 1.0)
    prominence = max(3.0, dynamic * 0.06)
    peaks, props = find_peaks(intensity, prominence=prominence, distance=4)
    candidate_indices = [i for i, p in enumerate(peaks) if abs(ts[p] - centre) <= search_radius]
    best = None
    for ia in candidate_indices:
        for ib in candidate_indices:
            pa, pb = peaks[ia], peaks[ib]
            if pa >= pb:
                continue
            x0, x1 = float(ts[pa]), float(ts[pb])
            separation = x1 - x0
            if separation < min_sep or separation > max_sep:
                continue
            midpoint = (x0 + x1) / 2.0
            segment = intensity[pa:pb + 1]
            valley = float(segment.min()) if len(segment) else float(intensity.min())
            prominence_score = float((props["prominences"][ia] + props["prominences"][ib]) / 2.0 / dynamic)
            contrast_score = max(0.0, float((min(intensity[pa], intensity[pb]) - valley) / dynamic))
            midpoint_error = abs(midpoint - centre) / max(search_radius, 1e-6)
            separation_error = abs(separation - 8.0) / 8.0
            bracket_bonus = 0.25 if x0 <= centre <= x1 else 0.0
            score = prominence_score + 0.8 * contrast_score + bracket_bonus - 1.3 * midpoint_error - 0.25 * separation_error
            row = {
                "score": float(score),
                "midpoint": midpoint,
                "outer_peak": x0,
                "inner_peak": x1,
                "wall_peak_separation_px": separation,
                "prominence_score": prominence_score,
                "contrast_score": contrast_score,
                "midpoint_error_px": abs(midpoint - centre),
            }
            if best is None or row["score"] > best["score"]:
                best = row
    if best is None:
        return {
            "score": np.nan, "midpoint": np.nan, "outer_peak": np.nan, "inner_peak": np.nan,
            "wall_peak_separation_px": np.nan, "prominence_score": np.nan,
            "contrast_score": np.nan, "midpoint_error_px": np.nan,
        }
    return best


def percent_deviation(values):
    values = values.astype(float)
    mean = values.mean(skipna=True)
    return (values - mean) / mean * 100.0 if np.isfinite(mean) and mean != 0 else values * np.nan


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(args.annotations)
    rows = []
    for _, r in ann.iterrows():
        if not all(np.isfinite(r[c]) for c in ["x1", "y1", "x2", "y2"]):
            continue
        frame_idx = int(r.frame_idx)
        frame_path = Path(args.frame_root) / r.video / f"{frame_idx:06d}.png"
        image = np.asarray(Image.open(frame_path).convert("L"), dtype=float)
        ts, intensity, manual_length = sample_profile(
            image, r.x1, r.y1, r.x2, r.y2,
            args.extension_px, args.oversample, args.smooth_sigma_samples,
        )
        near = detect_wall_midpoint(
            ts, intensity, 0.0, args.search_radius_px,
            args.min_wall_separation_px, args.max_wall_separation_px,
        )
        far = detect_wall_midpoint(
            ts, intensity, manual_length, args.search_radius_px,
            args.min_wall_separation_px, args.max_wall_separation_px,
        )
        width = far["midpoint"] - near["midpoint"] if np.isfinite(near["midpoint"]) and np.isfinite(far["midpoint"]) else np.nan
        rows.append({
            "image_id": r.image_id, "video": r.video, "condition": r.condition,
            "slice_1based": r.slice_1based, "frame_idx": frame_idx, "cluster_id": r.cluster_id,
            "manual_length_px": manual_length,
            "echo_width_px": width,
            "near_midpoint": near["midpoint"], "far_midpoint": far["midpoint"],
            "near_score": near["score"], "far_score": far["score"],
            "near_peak_separation_px": near["wall_peak_separation_px"],
            "far_peak_separation_px": far["wall_peak_separation_px"],
            "near_outer_peak": near["outer_peak"], "near_inner_peak": near["inner_peak"],
            "far_inner_peak": far["outer_peak"], "far_outer_peak": far["inner_peak"],
            "confidence": r.confidence, "lumen_visible": r.lumen_visible,
        })
    df = pd.DataFrame(rows)
    for video, idx in df.groupby("video").groups.items():
        df.loc[idx, "manual_pct_dev"] = percent_deviation(df.loc[idx, "manual_length_px"])
        df.loc[idx, "echo_pct_dev"] = percent_deviation(df.loc[idx, "echo_width_px"])
    df["pct_dev_error_pp"] = df.echo_pct_dev - df.manual_pct_dev
    df.to_csv(outdir / "wall_echo_oracle_comparison.csv", index=False)

    summary_rows = []
    for label, g in [("all", df)] + list(df.groupby("video")):
        err = g.pct_dev_error_pp
        summary_rows.append({
            "group": label,
            "n_total": len(g),
            "n_detected": int(np.isfinite(g.echo_width_px).sum()),
            "detection_rate": float(np.isfinite(g.echo_width_px).mean()),
            "pearson_pct_dev": corr(g.echo_pct_dev.to_numpy(float), g.manual_pct_dev.to_numpy(float)),
            "mae_pct_dev_pp": float(np.nanmean(np.abs(err))) if np.isfinite(err).any() else np.nan,
            "median_abs_pct_dev_error_pp": float(np.nanmedian(np.abs(err))) if np.isfinite(err).any() else np.nan,
            "manual_width_mean_px": float(g.manual_length_px.mean()),
            "echo_width_mean_px": float(g.echo_width_px.mean()),
            "manual_range_pp": float(np.nanmax(g.manual_pct_dev) - np.nanmin(g.manual_pct_dev)),
            "echo_range_pp": float(np.nanmax(g.echo_pct_dev) - np.nanmin(g.echo_pct_dev)) if np.isfinite(g.echo_pct_dev).any() else np.nan,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(outdir / "wall_echo_oracle_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"wrote {outdir / 'wall_echo_oracle_comparison.csv'}")


if __name__ == "__main__":
    main()
