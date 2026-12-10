#!/usr/bin/env python3
"""Calibrate ultrasound pixel-to-mm depth scale from GE B-mode depth ticks.

GE ultrasound screen captures (1024x768) contain a vertical depth scale on the
right side of the image. Depth tick rows appear as short horizontal marks;
minor ticks are spaced 2.5 mm apart and major (numbered, ~1 cm) ticks occur
every fourth minor interval. This script detects the tick rows in a narrow
vertical strip near the right edge, estimates the minor-tick pixel spacing,
and derives px_per_mm = spacing_px / 2.5.

Outputs per-video diagnostic annotated PNGs plus depth_scale_calibration.csv
and .json. Optionally updates ``scale_calibration`` objects inside protocol
JSON files (with timestamped backups), only for high-confidence detections.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (REPO_ROOT / "modern_prototype" / "batch_scaling"
                    / "experiment_manifest_batch.csv")


def _default_source_root() -> Path | None:
    """Locate a conventional local video directory, if one exists."""
    for c in [Path("videos"), Path("example_videos"), Path("data/videos")]:
        if c.is_dir():
            return c
    return None

MM_PER_MINOR_TICK = 2.5
MINOR_TICKS_PER_MAJOR = 4
MIN_PLAUSIBLE_INTERVAL_PX = 12.0   # 4.8 px/mm
MAX_PLAUSIBLE_INTERVAL_PX = 60.0   # 24 px/mm at 2.5 mm/tick
MIN_TICKS = 6
GRID_INLIER_FRAC_MIN = 0.75
GRID_TOL_PX = 3.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST),
                   help="Path to experiment manifest CSV "
                        "(default: batch_scaling/experiment_manifest_batch.csv).")
    p.add_argument("--source-root", default=None,
                   help="Root directory that video_relpath entries are "
                        "relative to. Defaults to auto-detecting the "
                        "projects/Ultrasound folder; 'none'/'' disables "
                        "prefixing.")
    p.add_argument("--output-dir", required=True,
                   help="Directory for diagnostic PNGs and summary CSV/JSON.")
    p.add_argument("--videos", nargs="+", default=None,
                   help="Optional video-name filters (comma-separated "
                        "values also accepted).")
    p.add_argument("--frame-idx", type=int, default=None,
                   help="Override manifest frame_idx for every video.")
    p.add_argument("--x0", type=int, default=918)
    p.add_argument("--x1", type=int, default=928)
    p.add_argument("--y-min", type=int, default=40)
    p.add_argument("--y-max", type=int, default=380)
    p.add_argument("--update-protocol-json", action="append", default=[],
                   help="Protocol JSON to update (repeatable). Only "
                        "high-confidence detections are written, with a "
                        "timestamped backup made first.")
    return p.parse_args(argv)


def resolve_path(path_str: str, base: Path = REPO_ROOT) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    candidate = base / p
    return candidate if candidate.exists() else p


def load_manifest(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def select_videos(df: pd.DataFrame, videos_filter) -> pd.DataFrame:
    """Return one row per unique (video, video_relpath)."""
    cols = [c for c in ("video", "video_relpath", "frame_idx", "time_s",
                        "condition") if c in df.columns]
    sub = df[cols].copy()
    if videos_filter:
        wanted = set()
        for item in videos_filter:
            wanted.update(v.strip() for v in str(item).split(",") if v.strip())
        sub = sub[sub["video"].isin(wanted)]
    # One frame per unique video/relpath: keep first manifest row.
    sub = sub.drop_duplicates(subset=["video", "video_relpath"], keep="first")
    return sub.reset_index(drop=True)


def read_frame(video_path: Path, frame_idx: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}")
        return frame
    finally:
        cap.release()


def tick_profiles(frame_bgr: np.ndarray, x0: int, x1: int, y0: int, y1: int):
    """Return (rows_y, bright_resid, dark_resid) for the depth-scale strip.

    Ticks may appear as bright marks on a dark ruler or dark marks on a bright
    one depending on capture/overlay. We therefore build two baseline-corrected
    residuals: a bright-tick score from a high row-percentile and a dark-tick
    score from the row median. Each is normalized by its MAD so they are
    comparable.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    x0 = max(0, min(x0, w - 2))
    x1 = max(x0 + 2, min(x1, w))
    y0 = max(0, min(y0, h - 2))
    y1 = max(y0 + 2, min(y1, h))
    strip = gray[y0:y1, x0:x1].astype(np.float64)
    rows_y = np.arange(y0, y1)

    def mad_norm(resid):
        resid = uniform_filter1d(resid, size=3, mode="nearest")
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        return resid / max(mad, 1e-6)

    p75 = np.percentile(strip, 75, axis=1)
    med = np.median(strip, axis=1)
    bright_resid = mad_norm(p75 - median_filter(p75, size=51, mode="nearest"))
    dark_resid = mad_norm(median_filter(med, size=51, mode="nearest") - med)
    return rows_y, bright_resid, dark_resid


def detect_tick_rows(rows_y, bright_resid, dark_resid):
    """Detect horizontal tick rows on either residual; merge & dedupe."""
    candidates = []  # (row, prominence)
    for resid in (bright_resid, dark_resid):
        peaks, props = find_peaks(
            resid,
            prominence=5.0,
            height=2.5,
            distance=12,
        )
        for pk, pr in zip(peaks, props.get("prominences", np.zeros(len(peaks)))):
            candidates.append((int(rows_y[pk]), float(pr)))
    if not candidates:
        return np.array([], dtype=int), np.array([])
    candidates.sort(key=lambda t: (-t[1], t[0]))
    chosen = []
    for row, pr in candidates:
        if all(abs(row - r) > 6 for r, _ in chosen):
            chosen.append((row, pr))
    chosen.sort(key=lambda t: t[0])
    rows = np.array([r for r, _ in chosen], dtype=int)
    proms = np.array([p for _, p in chosen])
    return rows, proms


def estimate_spacing(peak_rows):
    """Robust minor-tick spacing via consecutive-peak diffs and grid refit."""
    if len(peak_rows) < MIN_TICKS:
        return None
    diffs = np.diff(np.sort(peak_rows))
    plausible = diffs[(diffs >= MIN_PLAUSIBLE_INTERVAL_PX) &
                      (diffs <= MAX_PLAUSIBLE_INTERVAL_PX)]
    if len(plausible) < max(3, len(diffs) // 3):
        return None
    s0 = float(np.median(plausible))

    # Grid alignment: assign each peak an integer minor-tick index relative to
    # the first (topmost) detected row, then robustly refit y = a + b*index.
    y = np.sort(peak_rows).astype(float)
    idx = np.round((y - y[0]) / s0).astype(int)
    # Re-estimate offset: median residual after rounding.
    resid = y - (y[0] + idx * s0)
    # Refit slope/intercept on all rows (least squares is stable after rounding).
    A = np.vstack([np.ones_like(idx, dtype=float), idx.astype(float)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    intercept, slope = float(coef[0]), float(coef[1])
    if not (MIN_PLAUSIBLE_INTERVAL_PX <= slope <= MAX_PLAUSIBLE_INTERVAL_PX):
        return None
    grid_y = intercept + slope * idx
    inliers = np.abs(y - grid_y) <= GRID_TOL_PX
    inlier_frac = float(np.mean(inliers))
    outlier_rows = [float(v) for v in y[~inliers]]
    # Refit using inliers only for a cleaner slope.
    if np.sum(inliers) >= MIN_TICKS:
        yi, ii = y[inliers], idx[inliers].astype(float)
        A2 = np.vstack([np.ones_like(ii), ii]).T
        coef2, *_ = np.linalg.lstsq(A2, yi, rcond=None)
        intercept, slope = float(coef2[0]), float(coef2[1])
        grid_y = intercept + slope * ii
        resid_in = yi - grid_y
    else:
        resid_in = y[inliers] - grid_y[inliers] if np.any(inliers) else np.array([])

    return {
        "spacing_px": slope,
        "intercept_px": intercept,
        "tick_indices": idx.astype(int),
        "grid_y": grid_y,
        "inlier_frac": inlier_frac,
        "n_ticks": int(len(y)),
        "n_inliers": int(np.sum(inliers)),
        "resid_std_px": float(np.std(resid_in)) if resid_in.size else None,
        "minor_rows_y": [float(v) for v in y],
        "outlier_rows_y": outlier_rows,
    }


def calibrate_frame(frame_bgr, args):
    rows_y, bright_resid, dark_resid = tick_profiles(
        frame_bgr, args.x0, args.x1, args.y_min, args.y_max)
    peak_rows, prominences = detect_tick_rows(rows_y, bright_resid, dark_resid)
    tick_score = np.maximum(bright_resid, dark_resid)
    est = estimate_spacing(peak_rows)

    result = {
        "n_peaks_raw": int(len(peak_rows)),
        "peak_rows_y": [int(v) for v in peak_rows],
        "peak_prominences": [round(float(v), 3) for v in prominences],
    }
    if est is None:
        result.update(status="review_required", reason="insufficient_or_implausible_ticks")
        return result, rows_y, tick_score, peak_rows

    px_per_mm = est["spacing_px"] / MM_PER_MINOR_TICK
    plausible = (MIN_PLAUSIBLE_INTERVAL_PX <= est["spacing_px"] <= MAX_PLAUSIBLE_INTERVAL_PX)
    ok = (est["n_ticks"] >= MIN_TICKS
          and est["inlier_frac"] >= GRID_INLIER_FRAC_MIN
          and plausible
          and 4.0 <= px_per_mm <= 24.0)
    # Major ticks: every 4th minor index (index % 4 == 0 relative to zero row).
    # Dedupe indices so spurious double-detections cannot duplicate a major.
    major_idx = sorted({int(i) for i in est["tick_indices"]
                        if int(i) % MINOR_TICKS_PER_MAJOR == 0})
    major_rows = [float(est["intercept_px"] + est["spacing_px"] * i) for i in major_idx]

    result.update(
        status="auto_calibrated" if ok else "review_required",
        px_per_mm=round(px_per_mm, 4),
        minor_interval_px=round(est["spacing_px"], 4),
        zero_row_y=round(est["intercept_px"], 2),
        n_ticks=est["n_ticks"],
        n_inliers=est["n_inliers"],
        grid_inlier_frac=round(est["inlier_frac"], 4),
        resid_std_px=(round(est["resid_std_px"], 3)
                      if est["resid_std_px"] is not None else None),
        detection_rows_y=[int(round(v)) for v in est["minor_rows_y"]],
        outlier_rows_y=[int(round(v)) for v in est["outlier_rows_y"]],
        major_rows_y=[round(v, 1) for v in major_rows],
        spacings_px=sorted({round(float(d), 2) for d in np.diff(est["minor_rows_y"]) if d > 1}),
    )
    if not ok:
        result["reason"] = "failed_plausibility_checks"
    return result, rows_y, tick_score, peak_rows


def annotate_frame(frame_bgr, rows_y, darkness, peak_rows, result, args, out_png: Path):
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    # Draw strip outline.
    cv2.rectangle(img, (args.x0, args.y_min), (args.x1 - 1, args.y_max), (0, 255, 255), 1)
    # Dark ticks.
    for y in peak_rows:
        cv2.line(img, (args.x0 - 30, int(y)), (args.x0 - 1, int(y)), (0, 200, 255), 1)
        cv2.line(img, (args.x0, int(y)), (args.x0 + 30, int(y)), (0, 200, 255), 1)
    # Grid-fit minor rows in green; predicted major (1 cm) rows in cyan.
    if "detection_rows_y" in result:
        for y in result["detection_rows_y"]:
            cv2.line(img, (args.x0, int(y)), (w - 1, int(y)), (0, 255, 0), 1)
        for y in result.get("major_rows_y", []):
            cv2.line(img, (args.x0, int(round(y))), (w - 1, int(round(y))),
                     (255, 255, 0), 1)
    status = result.get("status", "error")
    ppm = result.get("px_per_mm")
    text1 = f"status={status}"
    text2 = f"px_per_mm={ppm if ppm is not None else 'NA'}"
    text3 = f"n_ticks={result.get('n_ticks', result.get('n_peaks_raw'))} inlier={result.get('grid_inlier_frac', 'NA')}"
    for i, t in enumerate((text1, text2, text3)):
        cv2.putText(img, t, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255) if status == "auto_calibrated" else (0, 0, 255), 2)
    # Mini darkness-profile sparkline in top-left corner.
    if len(darkness):
        prof = darkness - darkness.min()
        if prof.max() > 0:
            prof = (prof / prof.max() * 60).astype(np.uint8)
            base_y = h - 70
            for i, v in enumerate(prof):
                yy = args.y_min + int(i * (args.y_max - args.y_min) / max(1, len(prof) - 1))
                cv2.line(img, (5, base_y - int(v)), (25, base_y - int(v)), (255, 255, 255), 1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)


def update_protocol_json(json_path: Path, results: dict, timestamp: str):
    """Update scale_calibration for high-confidence videos. Returns report dict."""
    report = {"path": str(json_path), "updated": [], "skipped_user_confirmed": [],
              "skipped_low_confidence": [], "not_found": [], "error": None}
    try:
        data = json.loads(json_path.read_text())
    except Exception as e:  # noqa: BLE001
        report["error"] = f"failed to read: {e}"
        return report

    videos = data.get("videos") if isinstance(data, dict) else None
    if not isinstance(videos, dict):
        # Treat top-level dict of video entries as the videos map.
        if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
            videos = data
        else:
            report["error"] = "no 'videos' mapping found"
            return report

    changes = []
    for video, res in results.items():
        if res.get("status") != "auto_calibrated":
            report["skipped_low_confidence"].append(video)
            continue
        entry = videos.get(video)
        if entry is None:
            # Try suffix/prefix tolerant match.
            for k in videos:
                if k == video or k.startswith(video) or video.startswith(k):
                    entry = videos[k]
                    video = k
                    break
        if entry is None or not isinstance(entry, dict):
            report["not_found"].append(video)
            continue
        sc = entry.get("scale_calibration")
        if not isinstance(sc, dict):
            sc = {}
            entry["scale_calibration"] = sc
        if sc.get("user_confirmed") is True or sc.get("status") == "user_confirmed":
            report["skipped_user_confirmed"].append(video)
            continue
        notes = sc.get("notes") or ""
        method_note = ("Auto-calibrated from GE depth-scale tick spacing "
                       "(minor tick interval = 2.5 mm); requires visual review.")
        if method_note not in notes:
            notes = (notes + " " + method_note).strip() if notes else method_note
        sc.update({
            "status": "auto_calibrated",
            "px_per_mm": res.get("px_per_mm"),
            "method": "depth_scale_tick_detection",
            "user_confirmed": False,
            # Detailed tick-row arrays live in depth_scale_calibration.csv/json
            # and the diagnostic PNGs. Keep protocol entries compact.
            "minor_interval_px": res.get("minor_interval_px"),
            "grid_inlier_frac": res.get("grid_inlier_frac"),
            "notes": notes,
        })
        for k in ("point1_image_xy", "point2_image_xy", "true_distance_mm"):
            sc.setdefault(k, None)
        changes.append(video)
        report["updated"].append(video)

    if changes:
        backup = json_path.with_name(f"{json_path.name}.bak_{timestamp}")
        shutil.copy2(json_path, backup)
        json_path.write_text(json.dumps(data, indent=2) + "\n")
        report["backup"] = str(backup)
    return report


def main(argv=None):
    args = parse_args(argv)
    manifest_path = resolve_path(args.manifest)
    df = load_manifest(manifest_path)
    rows = select_videos(df, args.videos)

    if args.source_root in ("", "none", "None"):
        source_root = None
    elif args.source_root is None:
        source_root = _default_source_root()
        if source_root is None:
            print("WARNING: could not auto-detect source root; pass --source-root",
                  file=sys.stderr)
    else:
        source_root = resolve_path(args.source_root)

    out_dir = Path(args.output_dir)
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    records = []
    results_by_video = {}
    for _, row in rows.iterrows():
        video = str(row["video"])
        rel = str(row["video_relpath"])
        frame_idx = int(args.frame_idx if args.frame_idx is not None else row["frame_idx"])
        vpath = Path(rel) if source_root is None else source_root / rel
        rec = {"video": video, "video_relpath": rel, "frame_idx": frame_idx,
               "video_path": str(vpath), "status": "error", "reason": None}
        try:
            frame = read_frame(vpath, frame_idx)
            result, rows_y, darkness, peak_rows = calibrate_frame(frame, args)
            png = diag_dir / f"{video}_f{frame_idx}_depth_ticks.png"
            annotate_frame(frame, rows_y, darkness, peak_rows, result, args, png)
            rec.update(result)
            rec["diagnostic_png"] = str(png)
            results_by_video[video] = result
        except Exception as e:  # noqa: BLE001
            rec["reason"] = str(e)
        records.append(rec)
        print(f"[{rec['status']:>17}] {video}  px_per_mm={rec.get('px_per_mm')}  "
              f"ticks={rec.get('n_ticks', rec.get('n_peaks_raw'))}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(records)
    csv_path = out_dir / "depth_scale_calibration.csv"
    json_path = out_dir / "depth_scale_calibration.json"
    res_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(
        {"generated_utc": datetime.now(timezone.utc).isoformat(),
         "params": vars(args),
         "results": records}, indent=2) + "\n")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")

    proto_reports = []
    if args.update_protocol_json:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for pj in args.update_protocol_json:
            rep = update_protocol_json(resolve_path(pj), results_by_video, ts)
            proto_reports.append(rep)
            print(f"Protocol {rep['path']}: updated={len(rep['updated'])} "
                  f"user_confirmed_skipped={len(rep['skipped_user_confirmed'])} "
                  f"low_conf_skipped={len(rep['skipped_low_confidence'])} "
                  f"not_found={len(rep['not_found'])} error={rep['error']}")
        (out_dir / "protocol_update_report.json").write_text(
            json.dumps(proto_reports, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
