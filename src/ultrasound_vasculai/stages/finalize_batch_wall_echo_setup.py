#!/usr/bin/env python3
"""Finalize batch wall-echo setup from the interactive HTML export.

Consumes the exported setup JSON (FULL-SOURCE-FRAME endpoint coordinates,
produced by the index.html built by prepare_batch_wall_echo_setup.py) plus
batch_video_inventory.csv, and writes committable batch configs under
modern_prototype/batch_scaling/:

  * wall_echo_setup_batch.json   - per-video transect setup in CROP coords
  * prompt_config_batch.json     - per-video condition/crop_xywh/legacy_roi_xywh
  * experiment_manifest_batch.csv- three spaced target rows per usable video
                                 (20%/50%/80% of n_frames-1 by default) so
                                 first-pass/axis-guide estimation has enough
                                 windows; still tiny vs. full-video tracking
  * pump_protocol_batch.json     - pump/pulsatile protocol template
  * batch_validation.csv         - missing endpoints / invalid crops / protocols

For the three prototype videos the existing hand-tuned setup, crop and pump
protocol values are copied verbatim so the batch configs stay backwards
compatible with the prototype results.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MODERN_DIR = REPO_ROOT / "modern_prototype"
BATCH_DIR = MODERN_DIR / "batch_scaling"
EXISTING_SETUP = MODERN_DIR / "results" / "wall_echo_user_setup" / "wall_echo_setup_user.json"
EXISTING_PROMPT = MODERN_DIR / "prompt_config_multipoint.json"
EXISTING_PROTOCOL = MODERN_DIR / "pump_protocol_prototype.json"
MANUAL_ROOT = REPO_ROOT / "data" / "source_snapshot" / "manual_measurements" / "by_common"
SCRATCH_DEMO_DIR = MODERN_DIR / "scratch" / "batch_wall_echo_setup_demo"

MANIFEST_COLUMNS = [
    "video", "condition", "video_relpath", "manual_csv_relpath",
    "slice_1based", "frame_idx", "time_s", "cluster_id",
    "within_cluster_order", "video_fps", "video_width", "video_height",
    "video_nb_frames",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup-json",
                   default=str(MODERN_DIR / "scratch" / "batch_wall_echo_setup" / "wall_echo_setup.json"),
                   help="exported setup JSON with FULL-FRAME endpoint coordinates")
    p.add_argument("--inventory", default=str(BATCH_DIR / "batch_video_inventory.csv"))
    p.add_argument("--out-dir", default="",
                   help="output directory for batch configs (default "
                        "modern_prototype/batch_scaling; --demo-synthetic "
                        "defaults to a scratch demo dir instead)")
    p.add_argument("--crop-margin-x", type=float, default=45.0,
                   help="x margin added around the endpoint bounding box "
                        "when deriving crop_xywh (full-frame px)")
    p.add_argument("--crop-margin-y", type=float, default=50.0,
                   help="y margin added around the endpoint bounding box "
                        "when deriving crop_xywh (full-frame px)")
    p.add_argument("--legacy-margin", type=float, default=35.0,
                   help="margin added around the endpoint bounding box "
                        "when deriving legacy_roi_xywh (full-frame px); "
                        "35 px better approximates prototype ROI scale since "
                        "the endpoint bbox is mostly across-vessel")
    p.add_argument("--fractions", default="0.2,0.5,0.8",
                   help="comma-separated fractions of (n_frames-1) at which "
                        "to place the three manifest target frames per video "
                        "(should match prepare_batch_wall_echo_setup.py)")
    p.add_argument("--demo-videos", type=int, default=4,
                   help="number of videos to synthesise endpoints for in "
                        "--demo-synthetic mode")
    p.add_argument("--demo-synthetic", action="store_true",
                   help="self-test: synthesise endpoints for a few videos and "
                        "write outputs to a scratch demo dir (does NOT touch "
                        "the real batch_scaling outputs)")
    return p.parse_args()


def finite(*vals) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def clip_xywh(x, y, w, h, width, height):
    """Clip an xywh box to image bounds; returns None if degenerate."""
    x0 = int(round(min(max(x, 0), width - 1)))
    y0 = int(round(min(max(y, 0), height - 1)))
    x1 = int(round(min(max(x + w, 0), width)))
    y1 = int(round(min(max(y + h, 0), height)))
    w2, h2 = x1 - x0, y1 - y0
    if w2 < 1 or h2 < 1:
        return None
    return [x0, y0, w2, h2]


def bbox_xywh(x1, y1, x2, y2, mx, my, width, height):
    xmin, xmax = min(x1, x2), max(x1, x2)
    ymin, ymax = min(y1, y2), max(y1, y2)
    return clip_xywh(xmin - mx, ymin - my,
                     (xmax - xmin) + 2 * mx, (ymax - ymin) + 2 * my,
                     width, height)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_existing() -> tuple[dict, dict, dict]:
    setup = {v["video"]: v for v in load_json(EXISTING_SETUP)["videos"]}
    prompt = load_json(EXISTING_PROMPT).get("videos", {})
    protocol = load_json(EXISTING_PROTOCOL)
    return setup, prompt, protocol


def find_manual_csv(video: str) -> str:
    if not MANUAL_ROOT.exists():
        return ""
    hits = sorted(MANUAL_ROOT.glob(f"*/{video}.csv"))
    if not hits:
        return ""
    return hits[0].relative_to(REPO_ROOT).as_posix()


def infer_protocol(stem: str, condition: str, duration_s: float,
                   proto_protocol: dict) -> dict:
    """Infer a pump protocol entry; ambiguous cases are flagged for review."""
    s = stem.lower()
    scale_cal = json.loads(json.dumps(
        proto_protocol["videos"]["Day_1_7-28rpm_20231128165804"]["scale_calibration"]))
    dur = round(float(duration_s), 3) if np.isfinite(duration_s) else None

    def entry(protocol_type, rpm, segments, analysis_end_s, source, evidence):
        return {
            "protocol_type": protocol_type,
            "rpm": rpm,
            "evidence": evidence,
            "protocol_source": source,
            "review_status": "needs_user_review",
            "user_confirmed": False,
            "user_correction_notes": "",
            "analysis_start_s": None,
            "analysis_end_s": analysis_end_s,
            "scale_calibration": scale_cal,
            "segments": segments,
        }

    # Step protocol template: copy the user-accepted symmetric Day-1 segments.
    if "7-28" in s:
        segs = [dict(seg) for seg in
                proto_protocol["videos"]["Day_1_7-28rpm_20231128165804"]["segments"]]
        return entry("step", None, segs, None, "filename_inference",
                     "Filename suggests the symmetric 7-28 rpm step protocol; "
                     "segment times copied from the user-accepted Day-1 "
                     "prototype and MUST be verified against this video's "
                     "duration/spectrogram.")
    if "14rpm" in s:
        return entry("constant", 14.0,
                     [{"t_start_s": 0.0, "t_end_s": dur, "rpm": 14.0,
                       "label": "14rpm"}], None, "filename_inference",
                     "Filename contains '14rpm'; constant 14 rpm assumed.")
    if "7rpm" in s:
        return entry("constant", 7.0,
                     [{"t_start_s": 0.0, "t_end_s": dur, "rpm": 7.0,
                       "label": "7rpm"}], None, "filename_inference",
                     "Filename contains '7rpm'; constant 7 rpm assumed.")
    if condition == "nitroglycerin" or "nitroglycerine" in s:
        return entry("constant", 14.0,
                     [{"t_start_s": 0.0, "t_end_s": dur, "rpm": 14.0,
                       "label": "14rpm"}], None, "condition_inference",
                     "Nitroglycerine prototype ran at constant 14 rpm; assumed "
                     "here pending spectral confirmation.")
    if condition == "epicatechin" or "epctcn" in s:
        return entry("constant", 7.0,
                     [{"t_start_s": 0.0, "t_end_s": dur, "rpm": 7.0,
                       "label": "7rpm"}], None, "condition_inference",
                     "Epicatechin prototype ran at constant 7 rpm; constant "
                     "7 rpm is inferred here pending spectral confirmation. "
                     "The prototype's user-confirmed 270 s analysis cutoff is "
                     "video-specific and is deliberately NOT copied.")
    return entry("unknown", None, [], None, "needs_user_review",
                 "No rpm/condition hint could be inferred from the filename; "
                 "user must define segments after inspecting the video.")


def synthetic_setup(inventory: pd.DataFrame, n: int) -> dict:
    """Build a fake exported-setup JSON for self-testing."""
    vids = []
    # Prefer non-prototype videos so the conversion path is exercised; add a
    # prototype too so the preserved-values path is exercised.
    non_proto = inventory[~inventory["is_prototype"].astype(bool)]
    proto = inventory[inventory["is_prototype"].astype(bool)]
    picked = pd.concat([non_proto.head(max(n - min(len(proto), 1), 1)),
                        proto.head(1)])
    for _, r in picked.iterrows():
        w, h = float(r["width"]), float(r["height"])
        vids.append({
            "video": r["video"], "short_name": r["video"],
            "setup_frame_idx": int(r["n_frames"]) // 2,
            "x1": round(w * 0.55, 1), "y1": round(h * 0.45, 1),
            "x2": round(w * 0.57, 1), "y2": round(h * 0.55, 1),
            "min_wall_separation_px": 4.0,
            "max_wall_separation_px": 18.0 if "epctcn" in r["video"] else 13.0,
            "search_radius_px": 9.0, "extension_px": 22.0,
            "mask_gate": False, "gate_x0": None, "gate_x1": None,
        })
    return {"schema_version": 1, "created_utc": "synthetic-demo",
            "videos": vids}


def main():
    args = parse_args()
    inventory_path = Path(args.inventory)
    inventory = pd.read_csv(inventory_path)
    inv = {r["video"]: r for _, r in inventory.iterrows()}

    existing_setup, existing_prompt, existing_protocol = load_existing()
    proto_videos = set(existing_prompt.keys()) | set(existing_setup.keys())

    if args.demo_synthetic:
        setup_export = synthetic_setup(inventory, args.demo_videos)
        out_dir = Path(args.out_dir) if args.out_dir else SCRATCH_DEMO_DIR
    else:
        setup_path = Path(args.setup_json)
        if not setup_path.exists():
            raise SystemExit(f"setup JSON not found: {setup_path}\n"
                             "Run prepare_batch_wall_echo_setup.py and export "
                             "the JSON from index.html first.")
        setup_export = load_json(setup_path)
        out_dir = Path(args.out_dir) if args.out_dir else BATCH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_out, prompt_out = [], {}
    manifest_rows, validation = [], []
    seen_export = set()

    def validate(video, status, detail=""):
        validation.append({"video": video, "status": status, "detail": detail})

    for entry in setup_export.get("videos", []):
        video = entry["video"]
        seen_export.add(video)
        if video not in inv:
            validate(video, "not_in_inventory",
                     "video missing from batch_video_inventory.csv")
            continue
        r = inv[video]
        width, height = int(r["width"]), int(r["height"])
        is_proto = video in proto_videos

        if is_proto:
            # Preserve hand-tuned prototype values verbatim.
            if video in existing_setup:
                setup_out.append(dict(existing_setup[video]))
            if video in existing_prompt:
                prompt_out[video] = json.loads(json.dumps(existing_prompt[video]))
            validate(video, "preserved_prototype",
                     "setup/crop/protocol copied verbatim from prototype files")
        else:
            x1, y1, x2, y2 = (entry.get(k) for k in ("x1", "y1", "x2", "y2"))
            if not finite(x1, y1, x2, y2):
                validate(video, "missing_endpoints",
                         "x1/y1/x2/y2 not set; skipped")
                continue
            if not (0 <= min(x1, x2) and max(x1, x2) <= width
                    and 0 <= min(y1, y2) and max(y1, y2) <= height):
                validate(video, "endpoints_outside_frame",
                         f"endpoints outside {width}x{height}; clipped anyway")
            crop = bbox_xywh(x1, y1, x2, y2,
                             args.crop_margin_x, args.crop_margin_y,
                             width, height)
            legacy = bbox_xywh(x1, y1, x2, y2,
                               args.legacy_margin, args.legacy_margin,
                               width, height)
            if crop is None or legacy is None:
                validate(video, "invalid_crop", "degenerate crop after clipping")
                continue
            cx, cy = crop[0], crop[1]
            new = {k: entry[k] for k in entry
                   if k not in ("x1", "y1", "x2", "y2")}
            new.update({
                "x1": round(float(x1) - cx, 1),
                "y1": round(float(y1) - cy, 1),
                "x2": round(float(x2) - cx, 1),
                "y2": round(float(y2) - cy, 1),
            })
            # Gate coordinates (if ever enabled) are also crop-relative.
            for gk in ("gate_x0", "gate_x1"):
                if isinstance(new.get(gk), (int, float)):
                    new[gk] = round(float(new[gk]) - cx, 1)
            setup_out.append(new)
            prompt_out[video] = {
                "condition": str(r.get("condition", "")),
                "crop_xywh": crop,
                "legacy_roi_xywh": legacy,
            }
            validate(video, "ok",
                     f"crop_xywh={crop} legacy_roi_xywh={legacy}")

    # Prototype videos are useful even when the user does not re-click them:
    # copy their existing hand-tuned entries whenever they are in the inventory,
    # regardless of whether they appeared in the export.
    for video in sorted(proto_videos & set(inv)):
        if video in seen_export:
            continue
        if video in existing_setup:
            setup_out.append(dict(existing_setup[video]))
        if video in existing_prompt:
            prompt_out[video] = json.loads(json.dumps(existing_prompt[video]))
        validate(video, "preserved_prototype",
                 "setup/crop/protocol copied verbatim from prototype files; "
                 "not required in the export")
        seen_export.add(video)

    # Manifest: three spaced target rows per video that produced a usable
    # setup entry (same fractions as the setup frames, for first-pass /
    # axis-guide estimation windows).
    fracs = [float(x) for x in args.fractions.split(",") if x.strip()]
    setup_videos = {v["video"] for v in setup_out}
    for video in sorted(setup_videos):
        r = inv[video]
        n_frames = int(r["n_frames"])
        fps = float(r["fps"])
        for cluster_id, frac in enumerate(fracs):
            frame_idx = int(round(frac * (n_frames - 1)))
            frame_idx = min(max(frame_idx, 0), max(n_frames - 1, 0))
            manifest_rows.append({
                "video": video,
                "condition": str(r.get("condition", "")),
                "video_relpath": str(r.get("video_relpath", "")),
                "manual_csv_relpath": find_manual_csv(video),
                "slice_1based": frame_idx + 1,
                "frame_idx": frame_idx,
                "time_s": frame_idx / fps if fps > 0 else 0.0,
                "cluster_id": cluster_id,
                "within_cluster_order": 1,
                "video_fps": fps,
                "video_width": int(r["width"]),
                "video_height": int(r["height"]),
                "video_nb_frames": n_frames,
            })

    # Inventory videos absent from the export get no config/manifest rows but
    # are flagged so the user sees incomplete batch coverage.
    for video in sorted(set(inv) - seen_export):
        validate(video, "missing_from_setup_export",
                 "video in batch_video_inventory.csv but absent from the "
                 "exported setup JSON; no endpoints clicked")

    # Pump protocol batch file: prototype schema + per-video entries.
    proto_top = {k: v for k, v in existing_protocol.items()
                 if k != "videos"}
    proto_top["description"] = (
        "Per-video pump/pulsatile protocol metadata for the batch wall-tracking "
        "dataset. Entries inferred from filenames/conditions are "
        "USER-REVIEWABLE (user_confirmed=false); the three prototype entries "
        "are copied verbatim from pump_protocol_prototype.json.")
    proto_top["status"] = "provisional_inferred_user_reviewable"
    protocols = {}
    for video in sorted(setup_videos):
        if video in existing_protocol.get("videos", {}):
            protocols[video] = json.loads(
                json.dumps(existing_protocol["videos"][video]))
        else:
            r = inv[video]
            protocols[video] = infer_protocol(
                video, str(r.get("condition", "")),
                float(r.get("duration_s", np.nan)), existing_protocol)
            st = "ambiguous_protocol" if protocols[video]["protocol_type"] == "unknown" \
                else "protocol_inferred_needs_review"
            validate(video, st,
                     protocols[video]["protocol_source"])

    setup_doc = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Batch wall-echo setup. Prototype videos copied verbatim; "
                "other videos have endpoints converted to CROP coordinates.",
        "videos": setup_out,
    }
    prompt_doc = {
        "version": 1,
        "notes": "Auto-derived batch crops from full-frame endpoint clicks "
                 "(crop = endpoint bbox + margins, clipped to frame). SAM "
                 "point/box fields omitted: full-video wall tracking does not "
                 "use them. Prototype entries copied verbatim from "
                 "prompt_config_multipoint.json.",
        "videos": prompt_out,
    }
    protocol_doc = dict(proto_top)
    protocol_doc["videos"] = protocols

    (out_dir / "wall_echo_setup_batch.json").write_text(
        json.dumps(setup_doc, indent=2), encoding="utf-8")
    (out_dir / "prompt_config_batch.json").write_text(
        json.dumps(prompt_doc, indent=2), encoding="utf-8")
    pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS).to_csv(
        out_dir / "experiment_manifest_batch.csv", index=False)
    (out_dir / "pump_protocol_batch.json").write_text(
        json.dumps(protocol_doc, indent=2), encoding="utf-8")
    pd.DataFrame(validation).to_csv(out_dir / "batch_validation.csv", index=False)

    # Validate: reload everything we wrote.
    json.loads((out_dir / "wall_echo_setup_batch.json").read_text())
    json.loads((out_dir / "prompt_config_batch.json").read_text())
    json.loads((out_dir / "pump_protocol_batch.json").read_text())
    pd.read_csv(out_dir / "experiment_manifest_batch.csv")
    pd.read_csv(out_dir / "batch_validation.csv")

    ok_videos = {v["video"] for v in validation if v["status"] in
                 ("ok", "preserved_prototype")}
    all_videos = {v["video"] for v in validation}
    print(f"wrote batch configs to {out_dir}")
    print(f"  videos with usable setup: {len(setup_out)} "
          f"({len(ok_videos)} ok/preserved of {len(all_videos)} videos processed)")
    for v in validation:
        if v["status"] not in ("ok", "preserved_prototype"):
            print(f"  {v['status']}: {v['video']} - {v['detail']}")


if __name__ == "__main__":
    main()
