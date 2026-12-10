#!/usr/bin/env python3
"""Run static user-specified wall-echo transects on manual-measurement frames."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_modern_results import load_manual, safe_pearson, safe_spearman, pct_dev
from analyze_wall_echo_oracle import detect_wall_midpoint, sample_profile


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", required=True, help="wall_echo_setup.json exported from the GUI")
    p.add_argument("--manifest", default="modern_prototype/experiment_manifest.csv")
    p.add_argument("--frame-root", default="./frames")
    p.add_argument("--output-dir", default="modern_prototype/results/wall_echo_static")
    return p.parse_args()


def mask_gate(image, x0, x1):
    if not np.isfinite(x0) or not np.isfinite(x1):
        return image
    x0i = int(np.floor(min(x0, x1)))
    x1i = int(np.ceil(max(x0, x1)))
    if x1i < 0 or x0i >= image.shape[1] or x1i <= x0i:
        return image
    out = image.copy()
    left = max(x0i - 1, 0)
    right = min(x1i + 1, image.shape[1] - 1)
    x0c = max(x0i, 0)
    x1c = min(x1i, image.shape[1] - 1)
    if right <= x1c or left >= x0c:
        return out
    for x in range(x0c, x1c + 1):
        frac = (x - left) / max(right - left, 1)
        out[:, x] = (1 - frac) * out[:, left] + frac * out[:, right]
    return out


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    setup = json.loads(Path(args.setup).read_text(encoding="utf-8"))
    configs = {v["video"]: v for v in setup["videos"]}
    manifest = pd.read_csv(args.manifest)
    rows = []
    for _, r in manifest.iterrows():
        video = r.video
        if video not in configs:
            continue
        cfg = configs[video]
        frame_idx = int(r.frame_idx)
        frame_path = Path(args.frame_root) / video / f"{frame_idx:06d}.png"
        if not frame_path.exists():
            continue
        image = np.asarray(Image.open(frame_path).convert("L"), dtype=float)
        if cfg.get("mask_gate"):
            image = mask_gate(image, float(cfg.get("gate_x0") or np.nan), float(cfg.get("gate_x1") or np.nan))
        ts, intensity, nominal_length = sample_profile(
            image, cfg["x1"], cfg["y1"], cfg["x2"], cfg["y2"],
            float(cfg.get("extension_px", 22.0)), 6.0, 1.0,
        )
        near = detect_wall_midpoint(
            ts, intensity, 0.0, float(cfg.get("search_radius_px", 9.0)),
            float(cfg.get("min_wall_separation_px", 4.0)), float(cfg.get("max_wall_separation_px", 18.0)),
        )
        far = detect_wall_midpoint(
            ts, intensity, nominal_length, float(cfg.get("search_radius_px", 9.0)),
            float(cfg.get("min_wall_separation_px", 4.0)), float(cfg.get("max_wall_separation_px", 18.0)),
        )
        width = far["midpoint"] - near["midpoint"] if np.isfinite(near["midpoint"]) and np.isfinite(far["midpoint"]) else np.nan
        rows.append({
            "video": video, "condition": r.condition, "slice_1based": int(r.slice_1based),
            "frame_idx": frame_idx, "time_s": float(r.time_s), "cluster_id": int(r.cluster_id),
            "echo_width_px": width,
            "near_midpoint": near["midpoint"], "far_midpoint": far["midpoint"],
            "near_score": near["score"], "far_score": far["score"],
            "near_peak_separation_px": near["wall_peak_separation_px"],
            "far_peak_separation_px": far["wall_peak_separation_px"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no frames measured")
    df["echo_pct_dev"] = df.groupby("video")["echo_width_px"].transform(pct_dev)
    manual = load_manual(Path(__file__).resolve().parents[1])
    paired = df.merge(manual, on=["video", "condition", "slice_1based"], how="left", validate="many_to_one")
    paired["pct_dev_error_pp"] = paired.echo_pct_dev - paired.manual_pct_dev
    paired.to_csv(outdir / "wall_echo_static_comparison.csv", index=False)

    rows = []
    for label, g in [("all", paired)] + list(paired.groupby("video")):
        valid = g[np.isfinite(g.echo_width_px) & np.isfinite(g.manual_pct_dev)].copy()
        ep = valid.echo_pct_dev.to_numpy(float)
        mp = valid.manual_pct_dev.to_numpy(float)
        err = ep - mp
        rows.append({
            "group": label,
            "n_total": len(g),
            "n_detected": len(valid),
            "detection_rate": len(valid) / len(g) if len(g) else np.nan,
            "pearson_pct_dev": safe_pearson(ep, mp),
            "spearman_pct_dev": safe_spearman(ep, mp),
            "mae_pct_dev_pp": float(np.mean(np.abs(err))) if len(valid) else np.nan,
            "median_abs_pct_dev_error_pp": float(np.median(np.abs(err))) if len(valid) else np.nan,
            "echo_width_mean_px": float(valid.echo_width_px.mean()) if len(valid) else np.nan,
            "echo_range_pp": float(np.nanmax(ep) - np.nanmin(ep)) if len(valid) else np.nan,
            "manual_range_pp": float(np.nanmax(mp) - np.nanmin(mp)) if len(valid) else np.nan,
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "wall_echo_static_summary.csv", index=False)

    videos = list(paired.video.unique())
    fig, axes = plt.subplots(len(videos), 1, figsize=(10, 3.2 * len(videos)))
    if len(videos) == 1:
        axes = [axes]
    for ax, video in zip(axes, videos):
        g = paired[paired.video == video].sort_values("frame_idx")
        ax.plot(g.frame_idx, g.manual_pct_dev, "ko-", lw=1.8, label="manual")
        ax.plot(g.frame_idx, g.echo_pct_dev, "o--", color="#1f77b4", label="wall echo")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.grid(alpha=0.25)
        ax.set_title(video, fontsize=10)
        ax.set_ylabel("within-video deviation (%)")
    axes[-1].set_xlabel("video frame index")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_wall_echo_static_relative_change.png", dpi=180)

    print(summary.round(3).to_string(index=False))
    print(f"wrote {outdir / 'wall_echo_static_comparison.csv'}")


if __name__ == "__main__":
    main()
