#!/usr/bin/env python3
"""Prepare batch wall-echo setup assets for all *_converted.mp4 videos.

Scans a directory of converted ultrasound videos, probes each with OpenCV,
writes a small inventory CSV under modern_prototype/batch_scaling/, extracts a
few representative FULL frames per video into modern_prototype/scratch/, and
builds a standalone interactive setup HTML (from wall_echo_setup_template.html)
where the user clicks wall-echo transect endpoints A/B in FULL-SOURCE-FRAME
pixel coordinates.

The exported JSON is consumed by finalize_batch_wall_echo_setup.py, which
derives crop_xywh / legacy_roi_xywh and crop-coordinate endpoints.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
MODERN_DIR = REPO_ROOT / "modern_prototype"
DEFAULT_SOURCE_DIR = Path("./videos")
WINDOWS_SOURCE_DIR = Path("./videos")
MANIFEST_CSV = MODERN_DIR / "experiment_manifest.csv"

# Conservative wall-separation defaults taken from the three prototype setups
# (modern_prototype/results/wall_echo_user_setup/wall_echo_setup_user.json).
MIN_WALL_SEPARATION_PX = 4.0
SEARCH_RADIUS_PX = 9.0
EXTENSION_PX = 22.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR),
                   help="directory containing *_converted.mp4 files")
    p.add_argument("--batch-dir", default=str(MODERN_DIR / "batch_scaling"),
                   help="output dir for the committable inventory CSV")
    p.add_argument("--output-dir", default=str(MODERN_DIR / "scratch" / "batch_wall_echo_setup"),
                   help="scratch output dir for images + index.html (gitignored)")
    p.add_argument("--template", default=str(MODERN_DIR / "wall_echo_setup_template.html"))
    p.add_argument("--frames-per-video", type=int, default=3,
                   help="number of representative frames to extract per video")
    p.add_argument("--fractions", default="0.2,0.5,0.8",
                   help="comma-separated fractions of video duration at which "
                        "to place the setup frames (one per frame when "
                        "--frames-per-video is 1, otherwise evenly spaced)")
    p.add_argument("--max-videos", type=int, default=0,
                   help="if >0, only process the first N videos (smoke tests)")
    p.add_argument("--no-enhanced", action="store_true",
                   help="skip writing contrast-enhanced image variants")
    return p.parse_args()


def infer_condition(stem: str) -> str:
    """Best-effort experimental-condition label from the video stem."""
    s = stem.lower()
    if "epctcn" in s or "epicatechin" in s:
        return "epicatechin"
    if "nitroglycerine" in s or "nitroglycerin" in s:
        return "nitroglycerin"
    if "acetlycholine" in s or "acetylcholine" in s:
        return "acetylcholine"
    if "7-28" in s:
        return "7-28rpm"
    if "cutoff" in s:
        return "cutoff"
    if "14rpm" in s:
        return "14rpm"
    if "7rpm" in s:
        return "7rpm"
    return "unclassified"


def rpm_hint(stem: str) -> str:
    """Extract an rpm hint such as '7-28', '14', '7' from the stem."""
    s = stem.lower()
    if "7-28" in s:
        return "7-28"
    m = re.search(r"(\d+(?:\.\d+)?)\s*rpm", s)
    return m.group(1) if m else ""


def short_name(stem: str) -> str:
    s = stem.replace("_converted", "")
    s = re.sub(r"_\d{14}$", "", s)  # trailing YYYYMMDDHHMMSS timestamp
    s = s.replace("Day_", "D").replace("Day1_", "D1_")
    return s


def prototype_stems() -> set[str]:
    """Video stems already covered by the prototype pipeline."""
    stems = {"Day_1_7-28rpm_20231128165804",
             "Day_2_nitroglycerine_20231129173323",
             "Day_2_4.46microm_epctcn_20240814111722"}
    if MANIFEST_CSV.exists():
        try:
            stems |= set(pd.read_csv(MANIFEST_CSV)["video"].astype(str).unique())
        except Exception:
            pass
    return stems


def video_relpath(video_path: Path, source_dir: Path) -> str:
    """Path of the video relative to the projects/Ultrasound root when the
    source dir lives under All_together/, else the absolute path."""
    try:
        video_path.relative_to(source_dir)
    except ValueError:
        return str(video_path)
    for parent in [source_dir, *source_dir.parents]:
        if parent.name == "All_together":
            return (Path("All_together")
                    / video_path.relative_to(parent)).as_posix()
    # Generic release behaviour: paths are relative to the scan/source root.
    # This keeps project manifests portable within a dataset directory.
    return video_path.relative_to(source_dir).as_posix()


def probe_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration = n_frames / fps if fps > 0 else float("nan")
    return {"fps": fps, "width": width, "height": height,
            "n_frames": n_frames, "duration_s": duration}


def read_frame(path: Path, frame_idx: int) -> Image.Image | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def enhance(img: Image.Image) -> Image.Image:
    """Same 1-99 percentile contrast stretch as prepare_wall_echo_setup.py."""
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip((arr - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def frame_indices(n_frames: int, args) -> list[int]:
    if args.frames_per_video <= 1:
        fracs = [0.5]
    else:
        fracs = [float(x) for x in args.fractions.split(",") if x.strip()]
        if len(fracs) != args.frames_per_video:
            fracs = np.linspace(0.15, 0.85, args.frames_per_video).tolist()
    idx = []
    for f in fracs:
        i = int(round(float(f) * (n_frames - 1)))
        i = min(max(i, 0), max(n_frames - 1, 0))
        if i not in idx:
            idx.append(i)
    return idx


def main():
    args = parse_args()
    source_dir = Path(args.source_dir)
    if not source_dir.exists() and Path(str(DEFAULT_SOURCE_DIR)) != source_dir \
            and WINDOWS_SOURCE_DIR.exists():
        source_dir = WINDOWS_SOURCE_DIR
    if not source_dir.exists():
        raise SystemExit(f"source dir not found: {args.source_dir}")
    batch_dir = Path(args.batch_dir)
    outdir = Path(args.output_dir)
    (outdir / "images").mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(source_dir.glob("*_converted.mp4"))
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise SystemExit(f"no *_converted.mp4 files under {source_dir}")

    protos = prototype_stems()
    rows = []
    html_rows = []
    for vp in videos:
        stem = vp.name[: -len("_converted.mp4")]
        try:
            meta = probe_video(vp)
        except Exception as exc:
            print(f"warning: probe failed for {vp.name}: {exc}")
            continue
        condition = infer_condition(stem)
        rows.append({
            "video": stem,
            "filename": vp.name,
            "relpath": vp.name,
            "video_relpath": video_relpath(vp, source_dir),
            "fps": meta["fps"],
            "width": meta["width"],
            "height": meta["height"],
            "n_frames": meta["n_frames"],
            "duration_s": meta["duration_s"],
            "condition": condition,
            "rpm_hint": rpm_hint(stem),
            "is_prototype": stem in protos,
            "suggests_cutoff": "cutoff" in stem.lower(),
            # 7-28 rpm names denote the symmetric STEP protocol, not the
            # continuous-ramp "increasing_flow" experiment.
            "suggests_step_7_28": "7-28" in stem.lower(),
        })

        # Extract representative full frames + contrast-enhanced variants.
        frames = []
        fidxs = frame_indices(meta["n_frames"], args)
        for fi in fidxs:
            img = read_frame(vp, fi)
            if img is None:
                print(f"warning: could not decode {vp.name} frame {fi}")
                continue
            rel_orig = Path("images") / f"{stem}_f{fi:06d}_original.png"
            img.save(outdir / rel_orig)
            rel_enh = rel_orig
            if not args.no_enhanced:
                rel_enh = Path("images") / f"{stem}_f{fi:06d}_enhanced.png"
                enhance(img).save(outdir / rel_enh)
            frames.append({
                "frame_idx": fi,
                "original_image": rel_orig.as_posix(),
                "enhanced_image": rel_enh.as_posix(),
            })
        if not frames:
            print(f"warning: no frames extracted for {stem}; skipped in HTML")
            continue

        max_sep = 18.0 if "epctcn" in stem.lower() else 13.0
        ref = frames[len(frames) // 2]
        html_rows.append({
            "video": stem,
            "short_name": short_name(stem),
            "reference_frame_idx": ref["frame_idx"],
            "setup_frame_idx": ref["frame_idx"],
            "width": meta["width"],
            "height": meta["height"],
            "original_image": ref["original_image"],
            "enhanced_image": ref["enhanced_image"],
            "frames": frames,
            # Endpoints are intentionally null: the user clicks them in the
            # FULL-SOURCE-FRAME coordinate system.
            "x1": None, "y1": None, "x2": None, "y2": None,
            "min_wall_separation_px": MIN_WALL_SEPARATION_PX,
            "max_wall_separation_px": max_sep,
            "search_radius_px": SEARCH_RADIUS_PX,
            "extension_px": EXTENSION_PX,
            "mask_gate": False,
            "gate_x0": None,
            "gate_x1": None,
        })
        print(f"{stem}: {meta['width']}x{meta['height']} "
              f"{meta['fps']:.2f}fps {meta['n_frames']}f "
              f"({meta['duration_s']:.1f}s) -> {len(frames)} setup frames")

    inventory_path = batch_dir / "batch_video_inventory.csv"
    pd.DataFrame(rows).to_csv(inventory_path, index=False)
    print(f"wrote {inventory_path} ({len(rows)} videos)")

    # Standalone interactive setup HTML.
    html = Path(args.template).read_text(encoding="utf-8")
    # Clarify that clicks are FULL-SOURCE-FRAME coordinates, not crop coords.
    html = html.replace(
        "The intensity profile below the image shows the detector's view in pixels (px).",
        "The intensity profile below the image shows the detector's view in pixels (px). "
        "IMPORTANT: the images are FULL SOURCE FRAMES - clicked endpoint "
        "coordinates are FULL-FRAME pixels, not crop pixels. A later script "
        "derives the analysis crop automatically.")
    html = html.replace("annotated frame(s)", "setup frame(s)")
    html = html.replace("endpoints are per-video means in crop pixels",
                        "endpoints are FULL-SOURCE-FRAME pixels (x1,y1,x2,y2)")
    html = html.replace("__SETUP_DATA_JSON__", json.dumps(html_rows, separators=(",", ":")))
    (outdir / "index.html").write_text(html, encoding="utf-8")
    (outdir / "wall_echo_setup_default.json").write_text(
        json.dumps({"schema_version": 1, "created_utc": None,
                    "videos": html_rows}, indent=2), encoding="utf-8")
    (outdir / "open_wall_echo_setup.bat").write_text(
        '@echo off\r\nstart "" "%~dp0index.html"\r\n', encoding="ascii")
    print(f"wrote {outdir / 'index.html'} for {len(html_rows)} videos")

    readme = f"""# Batch wall-echo setup

This folder contains the interactive setup tool for scaling the
semi-automated wall-echo tracker to all `*_converted.mp4` videos.

## Steps

1. Serve this folder over local HTTP (pixel access is blocked on `file://`):

       python -m http.server 8777

   then open http://localhost:8777/ (or run `open_wall_echo_setup.bat`).

2. For each video button at the top:
   - Step through the extracted frames (20% / 50% / 80% of the video) and pick
     the clearest one showing both vessel walls.
   - Click endpoint **A** then endpoint **B** on the dark-band midpoints of the
     two wall echoes. Coordinates are FULL-SOURCE-FRAME pixels.
   - Tune min/max wall separation, search radius and extension while watching
     the intensity profile and cyan markers. Defaults are the conservative
     prototype values (min 4 px; max 13 px, or 18 px for epicatechin videos;
     search radius 9 px; extension 22 px).

3. Click **Export setup JSON** and save the file as
   `wall_echo_setup.json` inside this folder (or use Copy JSON and paste it
   into a file with that name).

4. From the repo root run:

       python modern_prototype/finalize_batch_wall_echo_setup.py \\
           --setup-json modern_prototype/scratch/batch_wall_echo_setup/wall_echo_setup.json

   This writes `modern_prototype/batch_scaling/wall_echo_setup_batch.json`,
   `prompt_config_batch.json`, `experiment_manifest_batch.csv`,
   `pump_protocol_batch.json` and `batch_validation.csv`. **Review
   `batch_validation.csv` and `pump_protocol_batch.json` before tracking** —
   fix `missing_endpoints`/`missing_from_setup_export` videos and confirm or
   correct every `needs_user_review` protocol.

## Intended batch command sequence (after finalize)

Set once per shell (paths are illustrative):

    BATCH=modern_prototype/batch_scaling
    BATCH_RESULTS=modern_prototype/results/batch_wall_echo

First-pass surface run over the spaced manifest target frames:

    python modern_prototype/run_wall_echo_surface.py \\
        --setup $BATCH/wall_echo_setup_batch.json \\
        --manifest $BATCH/experiment_manifest_batch.csv \\
        --prompt-config $BATCH/prompt_config_batch.json \\
        --output-dir $BATCH_RESULTS/surface

Axis-guided surface run using the first-pass q-time tracks:

    python modern_prototype/run_wall_echo_axis_surface.py \\
        --setup $BATCH/wall_echo_setup_batch.json \\
        --manifest $BATCH/experiment_manifest_batch.csv \\
        --prompt-config $BATCH/prompt_config_batch.json \\
        --guide-tracks $BATCH_RESULTS/surface/wall_echo_surface_qtime_tracks.csv.gz \\
        --output-dir $BATCH_RESULTS/axis_surface

Full-video axis run using the batch axis guides:

    python modern_prototype/run_wall_echo_axis_fullvideo.py \\
        --setup $BATCH/wall_echo_setup_batch.json \\
        --manifest $BATCH/experiment_manifest_batch.csv \\
        --prompt-config $BATCH/prompt_config_batch.json \\
        --axis-guides $BATCH_RESULTS/axis_surface/wall_echo_axis_guides.json \\
        --output-dir $BATCH_RESULTS/axis_fullvideo

Motion QC on the batch consensus tracks:

    python modern_prototype/postprocess_fullvideo_motion_qc.py \\
        --consensus $BATCH_RESULTS/axis_fullvideo/wall_echo_axis_fullvideo_consensus.csv \\
        --manifest $BATCH/experiment_manifest_batch.csv \\
        --prompt-config $BATCH/prompt_config_batch.json \\
        --output-dir $BATCH_RESULTS/motion_qc

Pulse/cycle analysis against the reviewed batch protocol:

    python modern_prototype/analyze_fullvideo_pulse.py \\
        --qc-csv $BATCH_RESULTS/motion_qc/wall_echo_axis_fullvideo_motion_qc.csv.gz \\
        --output-dir $BATCH_RESULTS/pulse_analysis \\
        --protocol-json $BATCH/pump_protocol_batch.json

Pulse-cycle QC:

    python modern_prototype/postprocess_pulse_cycle_qc.py \\
        --rows $BATCH_RESULTS/pulse_analysis/wall_echo_axis_fullvideo_pulse_rows.csv.gz \\
        --cycles $BATCH_RESULTS/pulse_analysis/wall_echo_axis_fullvideo_pulse_cycles.csv \\
        --output-dir $BATCH_RESULTS/pulse_analysis/cycle_qc

Inventory of all probed videos: `../batch_scaling/batch_video_inventory.csv`.
"""
    (outdir / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {outdir / 'README.md'}")


if __name__ == "__main__":
    main()
