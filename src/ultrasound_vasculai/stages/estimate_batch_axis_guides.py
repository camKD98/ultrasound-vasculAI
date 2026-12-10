#!/usr/bin/env python3
"""Estimate wall-axis guides from first-pass q-time tracks without re-decoding videos.

This is the guide-estimation portion of run_wall_echo_axis_surface.py split out
for batch scaling. The full-video tracker only needs the guide JSON; it does not
need a second cluster-window tracking pass merely to reuse the corrected axes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import run_wall_echo_axis_surface as axis_surface


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--guide-tracks", required=True,
                   help="first-pass wall_echo_surface_qtime_tracks.csv.gz")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--guide-min-points", type=int, default=5)
    p.add_argument("--guide-quality-min", type=float, default=0.10)
    p.add_argument("--guide-slope-tolerance", type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    wall_df, selected_df, by_video, frame_df = axis_surface.estimate_axis_guides(
        args.guide_tracks, args)
    axis_surface.write_axis_guide_outputs(outdir, wall_df, selected_df, by_video)
    frame_df.to_csv(outdir / "wall_echo_axis_guide_frames.csv.gz",
                    index=False, compression="gzip")
    print(f"wrote {outdir / 'wall_echo_axis_guides.json'}")
    if len(selected_df):
        cols = [c for c in ["video", "selected_wall", "applied_slope",
                            "selected_quality", "guide_reliable",
                            "selection_reason"] if c in selected_df]
        print(selected_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
