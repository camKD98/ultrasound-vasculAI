#!/usr/bin/env python3
"""Combine legacy motion-QC rows with replacement rows for selected methods.

This avoids re-decoding/reprocessing every video when only a small number of
videos have a user-approved non-default tracking method. Non-default videos
must already have motion-QC rows generated from the selected consensus.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_REGISTRY = HERE / "batch_scaling" / "tracking_method_registry.json"
DEFAULT_BASE = (HERE / "results" / "batch_wall_echo" / "motion_qc" /
                "wall_echo_axis_fullvideo_motion_qc.csv.gz")
DEFAULT_OUTPUT = (HERE / "results" / "batch_wall_echo" / "selected_tracking" /
                  "motion_qc" / "wall_echo_selected_motion_qc.csv.gz")


def read(path):
    return pd.read_csv(path, low_memory=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--base-motion-qc", default=str(DEFAULT_BASE))
    ap.add_argument("--replacement-motion-qc", action="append", required=True,
                    help="motion-QC CSV for selected non-default video(s); "
                         "may be repeated")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = ap.parse_args()

    reg = json.loads(Path(args.registry).read_text())
    default_method = reg.get("default_selected_method", "original_fixed_r14")
    entries = reg.get("videos", {})
    base = read(args.base_motion_qc)
    repl = pd.concat([read(p) for p in args.replacement_motion_qc],
                     ignore_index=True)
    repl = repl.drop_duplicates(["video", "frame_idx"], keep="last")

    out = base.copy()
    for col in repl.columns:
        if col not in out.columns:
            out[col] = pd.NA

    videos = sorted(out["video"].astype(str).unique())
    method_map = {v: entries.get(v, {}).get("selected_method", default_method)
                  for v in videos}
    status_map = {v: entries.get(v, {}).get("selection_status", "default_original")
                  for v in videos}
    review_map = {v: entries.get(v, {}).get("dynamic_review_status", "not_reviewed")
                  for v in videos}
    out["tracking_method_selected"] = out["video"].astype(str).map(method_map)
    out["tracking_selection_status"] = out["video"].astype(str).map(status_map)
    out["tracking_dynamic_review_status"] = out["video"].astype(str).map(review_map)
    if "dynamic_centers_used" in out.columns:
        out["dynamic_centers_used"] = out["dynamic_centers_used"].fillna(False)

    replacements = {}
    dynamic_videos = sorted(v for v, m in method_map.items() if m != default_method)
    for video in dynamic_videos:
        rv = repl[repl["video"].astype(str) == video].copy()
        if rv.empty:
            raise FileNotFoundError(f"no replacement motion-QC rows for {video}")
        idx = out.index[out["video"].astype(str) == video]
        frames = out.loc[idx, "frame_idx"].astype(int).to_numpy()
        rv["frame_idx"] = rv["frame_idx"].astype(int)
        rv = rv.set_index("frame_idx")
        missing = sorted(set(frames) - set(rv.index))
        extra = sorted(set(rv.index) - set(frames))
        if missing or extra:
            raise ValueError(f"{video}: replacement/base frame sets differ "
                             f"({len(missing)} missing, {len(extra)} extra)")
        aligned = rv.loc[frames]
        for col in repl.columns:
            if col in {"video", "frame_idx"}:
                continue
            out.loc[idx, col] = aligned[col].to_numpy()
        replacements[video] = {"n_rows_replaced": int(len(idx)),
                               "method": method_map[video]}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False,
               compression="gzip" if output.suffix == ".gz" else None)
    meta = {
        "script": str(Path(__file__).resolve()),
        "registry": str(Path(args.registry).resolve()),
        "base_motion_qc": str(Path(args.base_motion_qc).resolve()),
        "replacement_motion_qc": [str(Path(p).resolve()) for p in args.replacement_motion_qc],
        "output": str(output.resolve()),
        "n_rows": int(len(out)),
        "replacements": replacements,
    }
    meta_path = Path(str(output) + ".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {output} rows={len(out)} videos={out.video.nunique()}")
    print(f"replacements={sorted(replacements)}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
