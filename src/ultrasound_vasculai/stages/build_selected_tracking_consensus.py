#!/usr/bin/env python3
"""Build a per-video selected tracking consensus from expert method choices.

The original fixed-centre batch remains the default. Videos whose registry
entry selects an experimental method (currently ``dynamic_r10``) have their
rows replaced by rows from the corresponding experimental consensus CSV(s).
No measured values are blended within a video: each video comes from exactly
one tracking method.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_REGISTRY = HERE / "batch_scaling" / "tracking_method_registry.json"
DEFAULT_ORIGINAL = (HERE / "results" / "batch_wall_echo" / "axis_fullvideo" /
                    "wall_echo_axis_fullvideo_consensus.csv.gz")
DEFAULT_OUTPUT = (HERE / "results" / "batch_wall_echo" / "selected_tracking" /
                  "wall_echo_selected_consensus.csv.gz")


def read_csv(path):
    return pd.read_csv(path, low_memory=False)


def load_dynamic(paths):
    if not paths:
        return pd.DataFrame()
    parts = [read_csv(p) for p in paths]
    dyn = pd.concat(parts, ignore_index=True)
    # Later files win if a video/frame appears in more than one experimental
    # consensus. This is useful when validation runs were split by subset.
    dyn = dyn.drop_duplicates(["video", "frame_idx"], keep="last")
    return dyn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--original-consensus", default=str(DEFAULT_ORIGINAL))
    ap.add_argument("--dynamic-consensus", action="append", default=[],
                    help="Experimental dynamic-centre consensus CSV; may be "
                         "repeated for split output directories")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--metadata-output", default="",
                    help="Defaults to <output>.metadata.json")
    args = ap.parse_args()

    registry_path = Path(args.registry)
    reg = json.loads(registry_path.read_text())
    default_method = reg.get("default_selected_method", "original_fixed_r14")
    video_entries = reg.get("videos", {})

    orig = read_csv(args.original_consensus)
    dyn = load_dynamic(args.dynamic_consensus)
    required = {"video", "frame_idx"}
    if not required <= set(orig.columns):
        raise ValueError("original consensus lacks video/frame_idx columns")
    if not dyn.empty and not required <= set(dyn.columns):
        raise ValueError("dynamic consensus lacks video/frame_idx columns")

    # Union columns so experimental-only diagnostic columns (for example
    # dynamic_centers_used) are preserved without dropping original rows.
    out = orig.copy()
    if not dyn.empty:
        for col in dyn.columns:
            if col not in out.columns:
                out[col] = pd.NA

    methods = {}
    statuses = {}
    review_statuses = {}
    for video in sorted(out["video"].astype(str).unique()):
        ent = video_entries.get(video, {})
        methods[video] = ent.get("selected_method", default_method)
        statuses[video] = ent.get("selection_status", "default_original")
        review_statuses[video] = ent.get("dynamic_review_status", "not_reviewed")

    out["tracking_method_selected"] = out["video"].astype(str).map(methods)
    out["tracking_selection_status"] = out["video"].astype(str).map(statuses)
    out["tracking_dynamic_review_status"] = out["video"].astype(str).map(review_statuses)

    # Keep boolean method provenance clean for downstream pandas readers.
    # Original fixed-centre rows did not use dynamic priors; dynamic rows carry
    # their own True/False per-row value from the tracker.
    if "dynamic_centers_used" in out.columns:
        out["dynamic_centers_used"] = out["dynamic_centers_used"].fillna(False)

    replacement_summary = {}
    dynamic_videos = sorted(v for v, m in methods.items() if m == "dynamic_r10")
    for video in dynamic_videos:
        if dyn.empty or video not in set(dyn["video"].astype(str)):
            raise FileNotFoundError(
                f"registry selects dynamic_r10 for {video}, but no dynamic "
                "consensus rows for that video were supplied")
        out_idx = out.index[out["video"].astype(str) == video]
        out_frames = out.loc[out_idx, "frame_idx"].astype(int).to_numpy()
        dg = dyn[dyn["video"].astype(str) == video].copy()
        dg["frame_idx"] = dg["frame_idx"].astype(int)
        dg = dg.drop_duplicates("frame_idx", keep="last").set_index("frame_idx")
        missing = sorted(set(int(x) for x in out_frames) - set(int(x) for x in dg.index))
        extra = sorted(set(int(x) for x in dg.index) - set(int(x) for x in out_frames))
        if missing or extra:
            raise ValueError(
                f"{video}: dynamic/original frame sets differ "
                f"({len(missing)} missing, {len(extra)} extra)")
        aligned = dg.loc[out_frames]
        for col in dyn.columns:
            if col in {"video", "frame_idx"}:
                continue
            out.loc[out_idx, col] = aligned[col].to_numpy()
        replacement_summary[video] = {
            "method": "dynamic_r10",
            "n_rows_replaced": int(len(out_idx)),
            "frame_min": int(min(out_frames)),
            "frame_max": int(max(out_frames)),
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False,
               compression="gzip" if output_path.suffix == ".gz" else None)

    method_counts = (out.groupby(["video", "tracking_method_selected"],
                                 observed=True).size()
                       .reset_index(name="n_rows"))
    metadata = {
        "script": str(Path(__file__).resolve()),
        "registry": str(registry_path.resolve()),
        "original_consensus": str(Path(args.original_consensus).resolve()),
        "dynamic_consensus_inputs": [str(Path(p).resolve()) for p in args.dynamic_consensus],
        "output": str(output_path.resolve()),
        "n_rows": int(len(out)),
        "n_videos": int(out["video"].nunique()),
        "default_method": default_method,
        "method_counts": method_counts.to_dict(orient="records"),
        "dynamic_replacements": replacement_summary,
        "video_entries": video_entries,
    }
    meta_path = Path(args.metadata_output) if args.metadata_output else \
        Path(str(output_path) + ".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"wrote {output_path} rows={len(out)} videos={out['video'].nunique()}")
    print(f"dynamic replacements: {sorted(replacement_summary)}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
