#!/usr/bin/env python3
"""Chunked full-video wall-echo axis surface tracking.

This extends run_wall_echo_axis_surface.py from padded cluster windows around
manual measurement frames to the WHOLE source video, continuously, at the same
default time stride (--time-stride 3). The corrected per-video axis geometry
and the data-guided axis slope are reused from the existing
wall_echo_axis_surface run outputs (--axis-guides JSON); no validation-driven
tuning is performed here.

IMPORTANT — approximation, not exact global inference:
  The temporal Viterbi DP is solved inside long overlapping temporal chunks
  (--chunk-analysed-frames analysed frames, default 1000, with
  --chunk-overlap-analysed-frames analysed frames of lookahead/overlap,
  default 150) and the central non-overlapping portion of each chunk is
  stitched into the final per-frame consensus. Frames inside a chunk see DP
  context from the whole chunk (past overlap + future lookahead), so boundary
  frames are better constrained than a causal filter, but the solution is NOT
the exact global MAP over the full video — long-range dependencies longer
than one chunk are not propagated. This is documented as chunked approximate
full-video tracking.

Stitching rule: chunk i covers analysed-frame indices [s_i, s_i+L) and only
the first L-O analysed frames are kept (the final chunk keeps everything to
the end of the video). Kept ranges tile [0, N) exactly — every analysed frame
appears in the final consensus at most once; overlap frames are re-solved
with better context and their earlier-chunk solutions are discarded.

Decoding: each video is decoded exactly once, sequentially with cv2; only
analysed frames are candidate-enumerated. Per-frame candidate lists for the
overlap frames are cached and reused by the next chunk (no duplicate profile
sampling); the DP itself is re-run per chunk, which is the point of the
overlap. Video frames are never stored — only the current frame plus the
current chunk's candidate cache.

Outputs (under --output-dir, default
modern_prototype/results/wall_echo_axis_fullvideo/):
  - wall_echo_axis_fullvideo_consensus.csv      per analysed frame, all videos
  - qtime_tracks/<video>_qtime_tracks.csv.gz    OPTIONAL (--write-qtime-tracks,
                                                default OFF: full-video q-time
                                                CSVs are large)
  - fig_fullvideo_<video>_metrics.png           width/evidence/confidence series
  - fig_fullvideo_<video>_qtime_heatmap.png     downsampled q-time width (+conf)
  - qtime_matrices/<video>_qtime_mats.npz       compressed per-video width/conf
                                                q-time matrices + frame/q axes,
                                                so heatmaps can be regenerated
                                                without re-decoding the video.
                                                Also stores the exact per-q
                                                wall tracks aligned with
                                                width_mat/conf_mat:
                                                  near_mid_mat/far_mid_mat
                                                    (n_analysed, n_q) float32
                                                    wall midpoint positions
                                                    (NaN where unmeasured)
                                                  near_fallback_mat/
                                                  far_fallback_mat
                                                    (n_analysed, n_q) uint8
                                                    1 = wall used fallback
                                                    candidate. Meaningful only
                                                    where the corresponding
                                                    midpoint is finite; cells
                                                    with no candidate data
                                                    (width_mat NaN) read 0.
                                                  near_score_mat/
                                                  far_score_mat
                                                    (n_analysed, n_q) float32
                                                    per-wall candidate scores
                                                    (NaN where unmeasured)
                                                These are the exact values
                                                solved by the chunked DP —
                                                no re-solve needed for spatial
                                                review montages.
  - wall_echo_axis_fullvideo_run_metadata.json

Full videos contain setup / probe-motion / unmeasurable periods. Nothing here
forces an interpretation: fallback candidates, evidence_fraction,
q_confidence, spatial MAD and the detection gate are preserved per frame and
low-quality frames are explicitly flagged via `detected`/`quality_flag`.
No comparison against manual measurements is performed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_wall_echo_axis_surface as axs
from run_wall_echo_static import mask_gate

# Sanity bound on the cv2-reported frame count. Guards against bogus/NaN
# metadata materializing an analysed-frame list of hundreds of millions of
# entries (e.g. 1e9 frames / stride 3 -> ~3.3e8 ints).
MAX_PLAUSIBLE_VIDEO_FRAMES = 50_000_000

# Per-q consensus row columns, same order as the axis-surface tracks CSV.
QTRACK_COLS = [
    "video", "cluster_id", "frame_idx", "q_offset_px",
    "near_midpoint_px", "far_midpoint_px", "echo_width_px",
    "near_outer_peak_px", "near_inner_peak_px",
    "far_inner_peak_px", "far_outer_peak_px",
    "near_score", "far_score", "near_fallback", "far_fallback",
    "near_wall_peak_separation_px", "far_wall_peak_separation_px",
    "emission_cost", "temporal_only_width_px", "temporal_only_fallback",
    "q_min_wall_score", "q_spatial_dev_px", "q_temporal_jump_px",
    "q_confidence", "near_brightness_evidence", "far_brightness_evidence",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setup", default="modern_prototype/results/wall_echo_user_setup/wall_echo_setup_user.json")
    p.add_argument("--manifest", default="modern_prototype/experiment_manifest.csv")
    p.add_argument("--prompt-config", default="modern_prototype/prompt_config_multipoint.json")
    p.add_argument("--source-root", default="./videos")
    p.add_argument("--output-dir", default="modern_prototype/results/wall_echo_axis_fullvideo")
    p.add_argument("--axis-guides",
                   default="modern_prototype/results/wall_echo_axis_surface/wall_echo_axis_guides.json",
                   help="per-video corrected-axis guide JSON written by "
                        "run_wall_echo_axis_surface.py (selected wall/slope). "
                        "Reuses the data-guided axis selection; no retuning.")
    p.add_argument("--dynamic-centers-dir", default="",
                   help="optional directory of <video>_dynamic_centers.npz files "
                        "from build_dynamic_center_priors.py. When present, "
                        "near/far candidate and fallback search centres follow "
                        "the temporal prior; --search-radius-px remains the "
                        "LOCAL radius around those centres.")
    p.add_argument("--dynamic-centers-error-policy", choices=("strict", "fallback"),
                   default="strict",
                   help="strict (default): abort if an existing prior NPZ is malformed "
                        "or grid-incompatible; fallback: warn and use fixed endpoint "
                        "centres for that video instead. Missing prior files always "
                        "fall back because selective per-video priors are expected.")
    # Chunked DP controls (analysed frames, i.e. AFTER time_stride sampling).
    p.add_argument("--chunk-analysed-frames", type=int, default=1000,
                   help="analysed frames per temporal DP chunk (default 1000)")
    p.add_argument("--chunk-overlap-analysed-frames", type=int, default=150,
                   help="analysed frames of chunk overlap/lookahead kept as "
                        "DP context but re-solved by the next chunk (default 150)")
    # Analysis geometry / sampling — same defaults as run_wall_echo_axis_surface.
    p.add_argument("--search-radius-px", type=float, default=14.0,
                   help="override setup search radius for BOTH walls when >0")
    p.add_argument("--roi-half-width-px", type=float, default=15.0)
    p.add_argument("--roi-step-px", type=float, default=2.0)
    p.add_argument("--time-stride", type=int, default=3,
                   help="analyse every Nth source frame")
    p.add_argument("--max-candidates", type=int, default=4)
    p.add_argument("--move-weight", type=float, default=0.08)
    p.add_argument("--width-weight", type=float, default=0.02)
    p.add_argument("--sep-weight", type=float, default=0.02)
    p.add_argument("--spatial-position-weight", type=float, default=0.4)
    p.add_argument("--spatial-width-weight", type=float, default=0.25)
    p.add_argument("--spatial-sep-weight", type=float, default=0.05)
    p.add_argument("--coupling-weight", type=float, default=0.1)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--anchor-weight", type=float, default=0.2)
    p.add_argument("--bracket-bonus", type=float, default=0.0)
    p.add_argument("--brightness-weight", type=float, default=0.8)
    p.add_argument("--fallback-cost", type=float, default=1.5)
    # Detection gate (same thresholds as the cluster-window run).
    p.add_argument("--min-evidence-fraction", type=float, default=0.5)
    p.add_argument("--min-mean-min-score", type=float, default=0.0)
    p.add_argument("--max-spatial-mad-px", type=float, default=3.0)
    p.add_argument("--low-confidence-threshold", type=float, default=0.02,
                   help="DIAGNOSTIC ONLY: frames with mean_q_confidence below "
                        "this are flagged quality_flag=low_confidence in "
                        "addition to the detected gate (not part of `detected`)")
    # Frame selection / smoke-test controls.
    p.add_argument("--include-target-frames", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="also analyse exact manifest target frames (default on; "
                        "they are few and relevant for later comparison)")
    p.add_argument("--videos", default="",
                   help="comma-separated substrings; only process matching videos")
    p.add_argument("--max-analysed-frames", type=int, default=0,
                   help="if >0, truncate the analysed-frame list (smoke tests)")
    p.add_argument("--write-qtime-tracks", action="store_true",
                   help="write per-video q-time track CSVs (large; default off)")
    p.add_argument("--heatmap-max-rows", type=int, default=1600,
                   help="downsample q-time heatmaps to at most this many rows")
    return p.parse_args()


def slugify(video):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", video)


def quality_flag(cons, detected, args):
    """Categorise low-quality frames without forcing interpretation."""
    if detected:
        return "ok"
    w = cons.get("surface_weighted_width_px", np.nan)
    if not np.isfinite(w):
        return "no_width"
    if not np.isfinite(cons.get("evidence_fraction", np.nan)) or \
            cons["evidence_fraction"] < args.min_evidence_fraction:
        return "low_evidence"
    mms = cons.get("mean_min_wall_score", np.nan)
    if not np.isfinite(mms) or mms < args.min_mean_min_score:
        return "low_score"
    mad = cons.get("spatial_mad_px", np.nan)
    if not np.isfinite(mad) or mad > args.max_spatial_mad_px:
        return "high_spatial_mad"
    if not np.isfinite(cons.get("mean_q_confidence", np.nan)) or \
            cons["mean_q_confidence"] < args.low_confidence_threshold:
        return "low_confidence"
    return "low_quality"


def load_axis_guides(path):
    """Return {video: applied_slope_info} from a wall_echo_axis_guides.json."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for video, entry in payload.get("videos", {}).items():
        sel = entry.get("selected", {})
        applied = float(sel.get("applied_slope",
                                sel.get("selected_slope", 0.0)) or 0.0)
        reliable = bool(sel.get("guide_reliable", False))
        if not reliable:
            applied = 0.0
        out[video] = {
            "selected_wall": sel.get("selected_wall", "none"),
            "applied_slope": applied,
            "selected_slope": sel.get("selected_slope", np.nan),
            "guide_quality": sel.get("selected_quality", sel.get("guide_quality", np.nan)),
            "guide_reliable": reliable,
            "selection_reason": sel.get("selection_reason", ""),
            "slopes_consistent": bool(sel.get("slopes_consistent", False)),
            "slope_difference": sel.get("slope_difference", np.nan),
        }
    return out


def build_analysed_frames(nb_frames, stride, targets, include_targets, max_n):
    """Sorted analysed source-frame indices: stride frames (+ exact targets)."""
    fids = list(range(0, int(nb_frames), max(int(stride), 1)))
    if include_targets:
        tset = {int(t) for t in targets if 0 <= int(t) < int(nb_frames)}
        if tset:
            fids = sorted(set(fids) | tset)
    if max_n and max_n > 0:
        fids = fids[:int(max_n)]
    return fids


def chunk_bounds(n_analysed, chunk_len, overlap):
    """Yield (cs, ce, keep_end) analysed-index ranges per chunk.

    ce is exclusive; keep_end is the exclusive analysed index up to which
    this chunk's solution is kept (the overlap tail is re-solved by the next
    chunk). The final chunk keeps through n_analysed.
    """
    if n_analysed <= 0:
        return
    step = max(int(chunk_len) - int(overlap), 1)
    cs = 0
    while cs < n_analysed:
        ce = min(cs + int(chunk_len), n_analysed)
        keep_end = ce if ce >= n_analysed else ce - int(overlap)
        keep_end = max(keep_end, cs)  # degenerate safety
        yield cs, ce, keep_end
        if ce >= n_analysed:
            break
        cs = ce - int(overlap)


def process_video_fullvideo(video, rel, fps_fallback, cfg_axis, crop, args,
                            q_values, qv, frame_spec, stats, axis_info,
                            dynamic_center_path=None):
    """Decode once; run chunked DP; return (cons_rows, q_rows, width_mat,
    conf_mat, track_mats, meta). width_mat/conf_mat are (n_analysed, n_q)
    float arrays indexed by analysed-frame position. track_mats is a dict of
    the exact per-q wall-track matrices aligned with width_mat/conf_mat:
    near_mid_mat/far_mid_mat (float32 positions, NaN=unmeasured),
    near_fallback_mat/far_fallback_mat (uint8 flags), and
    near_score_mat/far_score_mat (float32 scores, NaN=unmeasured).

    frame_spec keys: stride, targets, include_targets, max_n. The analysed
    frame list is built HERE, after cv2 reports the true frame count, so a
    missing/NaN manifest count can never materialize a gigantic frame list.
    """
    path = Path(args.source_root) / rel
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        stats["missing_videos"].append(video)
        print(f"WARNING: could not open {path}")
        return [], [], None, None, None, {"error": "open_failed"}
    try:
        fps_cv = float(cap.get(cv2.CAP_PROP_FPS))
        nb_cv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = fps_cv if np.isfinite(fps_cv) and fps_cv > 0 else float(fps_fallback)
        if nb_cv <= 0:
            # cv2 reported no usable frame count: determine it by decoding
            # the file once, then reopen so analysis starts at frame 0.
            n_probe = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                n_probe += 1
            cap.release()
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                stats["missing_videos"].append(video)
                print(f"WARNING: could not reopen {path} after frame-count probe")
                return [], [], None, None, None, {"error": "open_failed"}
            nb_cv = n_probe
        if nb_cv <= 0 or nb_cv > MAX_PLAUSIBLE_VIDEO_FRAMES:
            raise RuntimeError(
                f"refusing to track {video}: cv2 frame count {nb_cv} for {path} "
                "is missing or implausible; the analysed-frame list would be "
                "unbounded. Fix the video container/metadata and retry.")
        # Requirement: frame count/fps come from cv2. The analysed-frame list
        # is built only now that the count is known.
        analysed = build_analysed_frames(
            nb_cv, frame_spec["stride"], frame_spec["targets"],
            frame_spec["include_targets"], frame_spec["max_n"])
        n_q = len(q_values)
        n_an = len(analysed)
        dynamic_lookup = None
        dynamic_meta = {}
        if dynamic_center_path:
            dz = np.load(dynamic_center_path)
            required = {"near_center_mat", "far_center_mat", "frame_idx", "q_values"}
            missing_keys = required - set(dz.files)
            if missing_keys:
                raise ValueError(f"dynamic-centre file {dynamic_center_path} missing {sorted(missing_keys)}")
            dq = np.asarray(dz["q_values"], dtype=float)
            if dq.shape != np.asarray(q_values, dtype=float).shape or \
                    not np.allclose(dq, q_values, atol=1e-6):
                raise ValueError(f"dynamic-centre q_values in {dynamic_center_path} do not match tracker q grid")
            dn = np.asarray(dz["near_center_mat"], dtype=np.float32)
            dfar = np.asarray(dz["far_center_mat"], dtype=np.float32)
            dfids = np.asarray(dz["frame_idx"], dtype=np.int64)
            if dn.ndim != 2 or dfar.ndim != 2 or dn.shape != dfar.shape or \
                    dn.shape[0] != len(dfids) or dn.shape[1] != n_q:
                raise ValueError(f"dynamic-centre matrices in {dynamic_center_path} have inconsistent shape")
            dynamic_lookup = {
                int(f): (dn[i], dfar[i]) for i, f in enumerate(dfids)
            }
            absent = sorted(set(int(f) for f in analysed) - set(dynamic_lookup))
            if absent:
                raise ValueError(
                    f"dynamic-centre file {dynamic_center_path} lacks {len(absent)} "
                    f"analysed frames for {video}; first={absent[:5]}")
            dynamic_meta = {
                "dynamic_center_path": str(dynamic_center_path),
                "dynamic_center_rows": int(len(dfids)),
            }
            dz.close()
        width_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        conf_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        # Exact per-q wall tracks, aligned with width_mat/conf_mat, persisted
        # to the NPZ so spatial review montages need not re-solve windows.
        near_mid_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        far_mid_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        near_fallback_mat = np.zeros((n_an, n_q), dtype=np.uint8)
        far_fallback_mat = np.zeros((n_an, n_q), dtype=np.uint8)
        near_score_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        far_score_mat = np.full((n_an, n_q), np.nan, dtype=np.float32)
        track_mats = {
            "near_mid_mat": near_mid_mat,
            "far_mid_mat": far_mid_mat,
            "near_fallback_mat": near_fallback_mat,
            "far_fallback_mat": far_fallback_mat,
            "near_score_mat": near_score_mat,
            "far_score_mat": far_score_mat,
        }

        cons_rows = []
        q_rows = []
        x, y, w, h = [int(v) for v in crop["crop_xywh"]]
        cfg_eff = dict(cfg_axis)
        gate = bool(cfg_eff.get("mask_gate"))
        gx0 = float(cfg_eff.get("gate_x0") or np.nan)
        gx1 = float(cfg_eff.get("gate_x1") or np.nan)

        cache = {}          # analysed index g -> (frame_idx, per_frame_nf)
        ai = 0              # pointer into analysed
        idx = 0             # current decoded source frame index
        last_needed = analysed[-1] if analysed else -1
        decoded = 0
        n_chunks = 0
        chunk_id = -1

        def solve_chunk(cs, ce, keep_end):
            nonlocal n_chunks
            n_chunks += 1
            present_g = sorted(g for g in cache if cs <= g < ce)
            fids = [cache[g][0] for g in present_g]
            nfs = [cache[g][1] for g in present_g]
            present_set = set(present_g)
            records = axs.solve_cluster(fids, nfs, args) if fids else []
            emitted = set()
            for t, g in enumerate(present_g):
                if g >= keep_end:
                    break  # present_g sorted; rest are overlap context only
                emitted.add(g)
                qrecs = records[t]
                cons = axs.consensus_frame(q_values, qrecs)
                mad = cons["spatial_mad_px"]
                detected = bool(
                    np.isfinite(cons["surface_weighted_width_px"])
                    and cons["evidence_fraction"] >= args.min_evidence_fraction
                    and np.isfinite(cons["mean_min_wall_score"])
                    and cons["mean_min_wall_score"] >= args.min_mean_min_score
                    and np.isfinite(mad) and mad <= args.max_spatial_mad_px
                )
                row = dict(cons)
                row.update({
                    "video": video, "chunk_id": chunk_id,
                    "frame_idx": int(fids[t]),
                    "seconds": float(fids[t]) / fps if fps > 0 else np.nan,
                    "detected": detected,
                    "quality_flag": quality_flag(cons, detected, args),
                })
                cons_rows.append(row)
                for qi, qr in enumerate(qrecs):
                    width_mat[g, qi] = qr["echo_width_px"]
                    conf_mat[g, qi] = qr["q_confidence"]
                    near_mid_mat[g, qi] = qr["near_midpoint"]
                    far_mid_mat[g, qi] = qr["far_midpoint"]
                    near_fallback_mat[g, qi] = qr["near_fallback"]
                    far_fallback_mat[g, qi] = qr["far_fallback"]
                    near_score_mat[g, qi] = qr["near_score"]
                    far_score_mat[g, qi] = qr["far_score"]
                    if args.write_qtime_tracks:
                        q_rows.append((
                            video, chunk_id, int(fids[t]), float(q_values[qi]),
                            qr["near_midpoint"], qr["far_midpoint"], qr["echo_width_px"],
                            qr["near_outer_peak_px"], qr["near_inner_peak_px"],
                            qr["far_inner_peak_px"], qr["far_outer_peak_px"],
                            qr["near_score"], qr["far_score"],
                            qr["near_fallback"], qr["far_fallback"],
                            qr["near_wall_peak_separation_px"],
                            qr["far_wall_peak_separation_px"],
                            qr["emission_cost"],
                            qr["temporal_only_width_px"], qr["temporal_only_fallback"],
                            qr["q_min_wall_score"], qr["q_spatial_dev_px"],
                            qr["q_temporal_jump_px"], qr["q_confidence"],
                            qr["near_brightness_evidence"], qr["far_brightness_evidence"],
                            chunk_id,
                        ))
            # Analysed frames in the kept range with no candidate data (bad crop,
            # decode gap): emit explicit low-quality rows so gaps are visible.
            for g in range(cs, min(keep_end, ce)):
                if g in emitted or g in present_set:
                    continue
                cons = {k: np.nan for k in (
                    "surface_center_width_px", "surface_median_width_px",
                    "surface_weighted_width_px", "surface_best_segment_width_px",
                    "surface_width_std_px", "temporal_width_px", "spatial_mad_px",
                    "evidence_fraction", "n_q_positions", "n_q_nonfallback",
                    "n_fallback_q", "n_near_fallback", "n_far_fallback",
                    "mean_min_wall_score", "min_wall_score", "mean_near_score",
                    "mean_far_score", "mean_q_confidence", "total_q_confidence")}
                cons.update({"weight_source": "", "width_source": "",
                             "n_q_positions": 0, "n_q_nonfallback": 0,
                             "n_fallback_q": 0, "n_near_fallback": 0,
                             "n_far_fallback": 0, "evidence_fraction": 0.0})
                row = dict(cons)
                row.update({
                    "video": video, "chunk_id": chunk_id,
                    "frame_idx": int(analysed[g]),
                    "seconds": float(analysed[g]) / fps if fps > 0 else np.nan,
                    "detected": False, "quality_flag": "missing_frame",
                })
                cons_rows.append(row)
            # Drop cache entries that can never belong to a future chunk.
            for g in [g for g in cache if g < keep_end]:
                del cache[g]

        bounds = list(chunk_bounds(n_an, args.chunk_analysed_frames,
                                   args.chunk_overlap_analysed_frames))
        bi = 0
        while idx <= last_needed and bi < len(bounds):
            cs, ce, keep_end = bounds[bi]
            ok, frame = cap.read()
            if not ok:
                break
            decoded += 1
            # Advance analysed pointer past frames < idx (safety; normally exact).
            while ai < n_an and analysed[ai] < idx:
                ai += 1
            if ai < n_an and analysed[ai] == idx:
                g = ai
                ai += 1
                if cs <= g < ce:
                    if 0 <= y and y + h <= frame.shape[0] and 0 <= x and x + w <= frame.shape[1]:
                        crop_img = frame[y:y + h, x:x + w]
                    else:
                        y0, y1 = max(y, 0), min(y + h, frame.shape[0])
                        x0, x1 = max(x, 0), min(x + w, frame.shape[1])
                        crop_img = frame[y0:y1, x0:x1]
                    if crop_img.size:
                        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY).astype(float)
                        if gate:
                            gray = mask_gate(gray, gx0, gx1)
                        try:
                            near_centers = far_centers = None
                            if dynamic_lookup is not None:
                                near_centers, far_centers = dynamic_lookup[int(idx)]
                            cache[g] = (idx, axs.frame_q_candidates(
                                gray, cfg_eff, q_values, qv, args,
                                near_centers=near_centers,
                                far_centers=far_centers))
                        except Exception as exc:
                            stats["profile_errors"] += 1
                            if stats["profile_errors"] <= 5:
                                print(f"WARNING: profile failed {video} frame {idx}: {exc}")
                    else:
                        stats["bad_crops"] += 1
                # Did we just decode the last analysed frame of this chunk?
                if g == ce - 1:
                    chunk_id += 1
                    solve_chunk(cs, ce, keep_end)
                    # Advance to next chunk; overlap entries stay in cache.
                    bi += 1
                    while bi < len(bounds) and bounds[bi][0] < keep_end:
                        # Should not happen with contiguous bounds; skip defensively.
                        bi += 1
            idx += 1

        # If decode ended early (truncated file), solve whatever tail remains so
        # partial results are still emitted rather than silently dropped.
        while bi < len(bounds):
            cs, ce, keep_end = bounds[bi]
            present = [g for g in cache if cs <= g < ce]
            if present:
                chunk_id += 1
                solve_chunk(cs, ce, keep_end)
            bi += 1

        stats["frames_decoded"] += decoded
        stats["frames_requested"] += n_an
        # Count ACTUAL missing_frame consensus rows (emitted for kept-range
        # analysed frames with no candidate data), not the row-count deficit.
        n_missing = sum(1 for r in cons_rows
                        if r.get("quality_flag") == "missing_frame")
        stats["frames_missing"] += n_missing
        meta = {
            "analysed_frames": analysed,  # consumed by caller, not serialized
            "video_nb_frames_cv2": nb_cv,
            "video_fps_cv2": fps_cv if np.isfinite(fps_cv) else None,
            "fps_used": fps,
            "fps_fallback_manifest": fps_fallback,
            "n_analysed_frames": n_an,
            "n_chunks": n_chunks,
            "chunk_analysed_frames": int(args.chunk_analysed_frames),
            "chunk_overlap_analysed_frames": int(args.chunk_overlap_analysed_frames),
            "frames_decoded": decoded,
            "consensus_rows": len(cons_rows),
            "n_missing_frame_rows": n_missing,
            **dynamic_meta,
        }
        return cons_rows, q_rows, width_mat, conf_mat, track_mats, meta
    finally:
        cap.release()


def write_metrics_figure(outdir, video, cons_df, fps):
    """Full-video width / evidence / confidence / quality time series."""
    if cons_df.empty:
        return None
    g = cons_df.sort_values("frame_idx")
    sec = g["seconds"].to_numpy(float) if "seconds" in g else g["frame_idx"].to_numpy(float) / fps
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1, 0.6]})
    ax = axes[0]
    ax.plot(sec, g["surface_weighted_width_px"], "-", color="#1f77b4", lw=1.0, label="weighted")
    ax.plot(sec, g["surface_best_segment_width_px"], "-", color="#2ca02c", lw=0.8, alpha=0.8, label="best-segment")
    ax.plot(sec, g["temporal_width_px"], "-", color="0.5", lw=0.6, alpha=0.6, label="temporal-only")
    ax.set_ylabel("echo width (px)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)
    axes[1].plot(sec, g["evidence_fraction"], "-", color="#9467bd", lw=0.9)
    axes[1].set_ylabel("evidence\nfraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.25)
    axes[2].plot(sec, g["mean_q_confidence"], "-", color="#d62728", lw=0.9)
    axes[2].set_ylabel("mean q\nconfidence")
    axes[2].grid(alpha=0.25)
    # Quality strip: detected=1, else 0; missing_frame shown distinctly.
    det = g["detected"].to_numpy(bool).astype(float)
    miss = (g["quality_flag"] == "missing_frame").to_numpy()
    det = np.where(miss, np.nan, det)
    axes[3].fill_between(sec, 0, det, step="post", color="#2ca02c", alpha=0.7, label="detected")
    axes[3].fill_between(sec, 0, np.where(np.isnan(det), 0, np.nan), step="post",
                         color="#d62728", alpha=0.5)
    axes[3].set_ylabel("detected")
    axes[3].set_ylim(-0.1, 1.2)
    axes[3].set_xlabel("time (s)")
    axes[3].grid(alpha=0.25)
    fig.suptitle(f"{video} — chunked full-video axis surface tracking", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = outdir / f"fig_fullvideo_{slugify(video)}_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def write_heatmap_figure(outdir, video, width_mat, conf_mat, analysed, fps, q_values,
                         max_rows):
    """Downsampled q-time width heatmap (+ confidence panel).

    width_mat/conf_mat are (n_analysed_time, n_q). Both panels are drawn with
    q (along-vessel offset, px) on the x axis and time (s) on the y axis,
    matching the cluster-window q-time heatmap convention. pcolormesh is used
    (rather than imshow+extent) so the irregular analysed-frame time grid —
    target frames are inserted between stride frames — is represented
    faithfully.
    """
    n_an, n_q = width_mat.shape
    if n_an == 0 or n_q == 0:
        return None
    step = max(1, int(np.ceil(n_an / max(int(max_rows), 1))))
    W = width_mat[::step, :]          # (time, q)
    C = conf_mat[::step, :]           # (time, q)
    fids = np.asarray(analysed, dtype=np.int64)[::step]
    sec = fids.astype(np.float64) / fps if fps and fps > 0 else fids.astype(np.float64)
    q = np.asarray(q_values, dtype=np.float64)
    # Meshgrid: rows = analysed times, cols = q offsets -> x=q, y=time.
    T, Q = np.meshgrid(sec, q, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6),
                             gridspec_kw={"width_ratios": [3, 1]})
    # NaN cells are not drawn (default transparent "bad" color).
    pcm = axes[0].pcolormesh(Q, T, W, shading="auto", cmap="viridis")
    axes[0].set_xlabel("along-vessel offset q (px)")
    axes[0].set_ylabel("time (s)")
    axes[0].set_title(f"{video}: surface echo width (px) — time rows decimated {step}x")
    fig.colorbar(pcm, ax=axes[0], fraction=0.04, pad=0.02, label="width (px)")
    pcm2 = axes[1].pcolormesh(Q, T, C, shading="auto", cmap="magma")
    axes[1].set_xlabel("along-vessel offset q (px)")
    axes[1].set_ylabel("time (s)")
    axes[1].set_title("q_confidence")
    fig.colorbar(pcm2, ax=axes[1], fraction=0.05, pad=0.02, label="q_confidence")
    fig.tight_layout()
    path = outdir / f"fig_fullvideo_{slugify(video)}_qtime_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "qtime_tracks").mkdir(exist_ok=True)

    L, O = int(args.chunk_analysed_frames), int(args.chunk_overlap_analysed_frames)
    if L < 10:
        raise ValueError("--chunk-analysed-frames must be >= 10")
    if O < 0 or O >= L - 1:
        raise ValueError("--chunk-overlap-analysed-frames must satisfy 0 <= O < L-1")

    setup = json.loads(Path(args.setup).read_text(encoding="utf-8"))
    configs = {v["video"]: v for v in setup["videos"]}
    prompt = json.loads(Path(args.prompt_config).read_text(encoding="utf-8"))
    crops = prompt.get("videos", {})
    manifest = pd.read_csv(args.manifest)
    axis_guides = load_axis_guides(args.axis_guides)
    q_values = axs.q_values_for(args)

    wanted = [s.strip() for s in args.videos.split(",") if s.strip()]

    stats = {"frames_decoded": 0, "frames_requested": 0, "frames_missing": 0,
             "bad_crops": 0, "profile_errors": 0, "missing_videos": [],
             "skipped_no_config": [], "videos_processed": 0,
             "consensus_rows": 0}
    all_cons = []
    video_meta = {}
    fig_paths = []

    for video, vrows in manifest.groupby("video", sort=False):
        if wanted and not any(s.lower() in video.lower() for s in wanted):
            continue
        if video not in configs or video not in crops:
            stats["skipped_no_config"].append(video)
            print(f"WARNING: missing setup/crop config for {video}; skipping")
            continue
        cfg = configs[video]
        guide = axis_guides.get(video, {})
        applied_slope = float(guide.get("applied_slope", 0.0) or 0.0)
        cfg_axis, geom = axs.corrected_axis_geometry(cfg, applied_slope)
        qv = geom["v_axis"]
        rel = str(vrows.iloc[0].video_relpath)
        fps_fallback = float(vrows.iloc[0].video_fps) if np.isfinite(vrows.iloc[0].video_fps) else np.nan
        targets = sorted(int(f) for f in vrows.frame_idx.unique())

        # The analysed-frame list is built inside process_video_fullvideo
        # AFTER cv2 reports the true frame count, so a missing/NaN manifest
        # nb_frames can never materialize a gigantic frame list.
        frame_spec = {
            "stride": args.time_stride,
            "targets": targets,
            "include_targets": args.include_target_frames,
            "max_n": args.max_analysed_frames,
        }

        axis_info = {
            "selected_wall": guide.get("selected_wall", "none"),
            "guide_slope": float(geom["slope"]),
            "guide_applied_slope": applied_slope,
            "guide_selected_slope": guide.get("selected_slope", np.nan),
            "guide_quality": guide.get("guide_quality", np.nan),
            "guide_reliable": bool(guide.get("guide_reliable", False)),
            "selection_reason": guide.get("selection_reason", ""),
            "slopes_consistent": bool(guide.get("slopes_consistent", False)),
            "slope_difference": guide.get("slope_difference", np.nan),
            "axis_tilt_deg": float(geom["axis_tilt_deg"]),
            "rotation_deg": float(geom["rotation_deg"]),
            "u0": geom["u0"], "v0": geom["v0"],
            "u_rot": geom["u_rot"], "v_axis": geom["v_axis"],
            "original_length_px": geom["original_length_px"],
            "corrected_length_px": geom["corrected_length_px"],
            "search_radius_px": (float(args.search_radius_px)
                                 if float(args.search_radius_px or 0) > 0
                                 else float(cfg_axis.get("search_radius_px", 9.0))),
        }

        dynamic_center_path = None
        if args.dynamic_centers_dir:
            candidate = Path(args.dynamic_centers_dir) / f"{slugify(video)}_dynamic_centers.npz"
            if candidate.exists():
                dynamic_center_path = candidate
            else:
                print(f"WARNING: no dynamic-centre prior for {video} at {candidate}; using fixed endpoint centres")

        def run_process(center_path):
            return process_video_fullvideo(
                video, rel, fps_fallback, cfg_axis, crops[video], args,
                q_values, qv, frame_spec, stats, axis_info,
                dynamic_center_path=center_path)

        try:
            cons_rows, q_rows, width_mat, conf_mat, track_mats, meta = run_process(dynamic_center_path)
        except ValueError as exc:
            if not (dynamic_center_path and args.dynamic_centers_error_policy == "fallback"
                    and "dynamic-centre" in str(exc)):
                raise
            print(f"WARNING: invalid dynamic-centre prior for {video}: {exc}; "
                  "using fixed endpoint centres")
            dynamic_center_path = None
            cons_rows, q_rows, width_mat, conf_mat, track_mats, meta = run_process(None)
        analysed_eff = meta.pop("analysed_frames", [])
        for r in cons_rows:
            r.update(axis_info)
            r["dynamic_centers_used"] = bool(dynamic_center_path)
        all_cons.extend(cons_rows)
        video_meta[video] = meta
        stats["videos_processed"] += 1
        stats["consensus_rows"] += len(cons_rows)

        # Optional q-time tracks: write per video and free immediately.
        if args.write_qtime_tracks and q_rows:
            # cluster_id slot carries the chunk_id in full-video mode; the
            # trailing chunk_id column repeats it for convenience.
            qdf = pd.DataFrame(q_rows, columns=QTRACK_COLS + ["chunk_id"])
            qpath = outdir / "qtime_tracks" / f"{slugify(video)}_qtime_tracks.csv.gz"
            qdf.to_csv(qpath, index=False, compression="gzip")
            print(f"  wrote {qpath} ({len(qdf)} rows)")

        cons_df = pd.DataFrame(cons_rows)
        if not cons_df.empty:
            p = write_metrics_figure(outdir, video, cons_df,
                                     meta.get("fps_used", np.nan) or np.nan)
            if p:
                fig_paths.append(p)
            p2 = write_heatmap_figure(outdir, video, width_mat, conf_mat,
                                      analysed_eff, meta.get("fps_used", np.nan),
                                      q_values, args.heatmap_max_rows)
            if p2:
                fig_paths.append(p2)

        # Persist the full-resolution q-time matrices (compressed) plus the
        # frame/q axes so heatmaps and downstream analysis can be regenerated
        # without re-decoding or re-tracking the video.
        if width_mat is not None and conf_mat is not None and width_mat.size:
            npz_dir = outdir / "qtime_matrices"
            npz_dir.mkdir(exist_ok=True)
            fids_eff = np.asarray(analysed_eff, dtype=np.int64)
            fps_used = meta.get("fps_used", np.nan)
            secs = (fids_eff.astype(np.float64) / float(fps_used)
                    if np.isfinite(fps_used) and fps_used > 0
                    else np.full(len(fids_eff), np.nan))
            npz_path = npz_dir / f"{slugify(video)}_qtime_mats.npz"
            npz_arrays = {
                "width_mat": width_mat,          # (n_analysed, n_q) float32, NaN=unmeasured
                "conf_mat": conf_mat,            # (n_analysed, n_q) float32 q_confidence
                "frame_idx": fids_eff,           # source frame index per row
                "seconds": secs,                 # seconds per row (NaN if fps unknown)
                "q_values": np.asarray(q_values, dtype=np.float64),
                "time_stride": np.int64(args.time_stride),
            }
            if track_mats:
                # Exact per-q wall tracks solved by the chunked DP (see
                # module docstring for dtypes/semantics). Fallback flags read
                # 0 where no candidate data exists (mask via width_mat NaN).
                npz_arrays.update(track_mats)
            np.savez_compressed(npz_path, **npz_arrays)
            print(f"  wrote {npz_path} ({width_mat.shape[0]}x{width_mat.shape[1]})")
        print(f"{video}: {len(cons_rows)} consensus frames "
              f"({meta.get('n_chunks', 0)} chunks, {meta.get('n_analysed_frames', 0)} analysed, "
              f"{meta.get('frames_decoded', 0)} decoded); "
              f"axis={axis_info['selected_wall']} slope={applied_slope:.4f}")

    # ---- consensus CSV -------------------------------------------------
    cons_all = pd.DataFrame(all_cons)
    cons_path = outdir / "wall_echo_axis_fullvideo_consensus.csv"
    if not cons_all.empty:
        cons_all = cons_all.sort_values(["video", "frame_idx"]).reset_index(drop=True)
        cons_all.to_csv(cons_path, index=False)
    else:
        cons_all.to_csv(cons_path, index=False)

    # ---- metadata ------------------------------------------------------
    metadata = {
        "arguments": vars(args),
        "method": {
            "mode": "chunked approximate full-video tracking — NOT exact global DP",
            "approximation": (
                f"temporal Viterbi solved per chunk of {L} analysed frames with "
                f"{O} analysed frames of overlap/lookahead; only the first "
                f"{L - O} analysed frames of each non-final chunk are kept, so "
                "kept ranges tile the analysed-frame sequence with no duplicates. "
                "Overlap frames are re-solved with two-sided context and their "
                "first-chunk solutions discarded. Long-range dependencies beyond "
                "one chunk are not propagated."),
            "frame_selection": (
                f"every {args.time_stride}-th source frame over the full video "
                + ("plus exact manifest target frames" if args.include_target_frames
                   else "(stride only)")
                + (f"; truncated to {args.max_analysed_frames} analysed frames"
                   if args.max_analysed_frames else "")),
            "decoding": "single sequential cv2 decode per video; frames never stored; "
                        "candidate lists for overlap frames cached and reused by next chunk",
            "axis_geometry": "same corrected_axis_geometry as run_wall_echo_axis_surface; "
                             "per-video slope read from --axis-guides JSON "
                             "(wall_echo_axis_surface outputs), not retuned",
            "detection_gate": "same thresholds as run_wall_echo_axis_surface "
                              "(min_evidence_fraction, min_mean_min_score, "
                              "max_spatial_mad_px); quality_flag adds diagnostic "
                              "categories incl. low_confidence and missing_frame",
            "unmeasurable_periods": "no interpretation forced; fallback candidates, "
                                    "evidence/confidence/spatial metrics preserved per frame",
            "qtime_matrix_arrays": (
                "each qtime_matrices/<video>_qtime_mats.npz contains width_mat/"
                "conf_mat (float32, NaN=unmeasured) plus the exact per-q wall "
                "tracks aligned with them: near_mid_mat/far_mid_mat (float32 "
                "midpoint positions, NaN=unmeasured), near_fallback_mat/"
                "far_fallback_mat (uint8, 1=fallback candidate; 0 where no "
                "candidate data — mask via width_mat NaN), and "
                "near_score_mat/far_score_mat (float32 per-wall scores, "
                "NaN=unmeasured). These are the values solved by the chunked "
                "DP, not re-solved approximations."),
            "validation": "none — manual measurements are not used here",
        },
        "axis_guides_file": str(args.axis_guides),
        "videos": video_meta,
        "stats": stats,
        "outputs": {
            "consensus_csv": str(cons_path),
            "qtime_tracks_dir": str(outdir / "qtime_tracks"),
            "qtime_tracks_written": bool(args.write_qtime_tracks),
            "qtime_matrices_dir": str(outdir / "qtime_matrices"),
            "figures": fig_paths,
        },
    }
    meta_path = outdir / "wall_echo_axis_fullvideo_run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(f"consensus rows: {len(cons_all)}; decoded {stats['frames_decoded']}, "
          f"missing {stats['frames_missing']}")
    print(f"wrote {cons_path} and {meta_path}")


if __name__ == "__main__":
    main()
