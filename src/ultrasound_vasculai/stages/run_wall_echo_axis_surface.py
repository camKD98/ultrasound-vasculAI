#!/usr/bin/env python3
"""Data-guided wall-echo surface tracker with corrected analysis geometry.

This is run_wall_echo_surface.py plus two experiment changes:

  1. Vessel-axis correction: the first-pass wall_echo_surface q-time tracks are
     used to estimate, per video and per wall, the slope of wall midpoint t
     versus along-vessel transect offset q (t = a*q + b). The more reliable
     wall's slope defines a corrected along-vessel direction v proportional to
     v0 + a*u0 and a corrected across-vessel transect direction u_rot. Only the
     analysis coordinate geometry changes; image pixels are never rotated and
     interpolation still samples the original frame.
  2. Wider representable wall search: --search-radius-px (default 14 px)
     overrides the setup search radius for both near and far walls when >0,
     so outward-moving echoes can become candidates. Values <=0 retain the
     configurable setup fallback.

The tracking core is unchanged: brightness-aware candidates, iterated
spatial/temporal Viterbi coupling, confidence aggregation and the same
validation outputs, under the wall_echo_axis_surface prefix.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_modern_results import load_manual, safe_pearson, safe_spearman, pct_dev
from analyze_wall_echo_oracle import sample_profile
from run_wall_echo_static import mask_gate

# Representative clusters for wall_echo_axis_surface_qtime_examples.png:
# (video-name substring, cluster_id). Matched case-insensitively.
EXAMPLE_CLUSTERS = [
    ("day_1", 3),                  # Day_1_7-28rpm cluster 3
    ("nitroglycerine", 3),         # nitroglycerin cluster 3
    ("epctcn", 2),                 # epicatechin cluster 2
]

# Confidence formula constants (documented, not tuned):
#   q_confidence = (CONF_EPS + clip(min_wall_score, 0, inf)) * fb_factor
#                  / ((1 + spatial_dev_px) * (1 + temporal_jump_px))
# fb_factor = CONF_FALLBACK_FACTOR when either wall chose a fallback
# candidate else 1.0. spatial_dev_px = |width_q - median width over
# non-fallback q on the same frame|; temporal_jump_px = |width_q(t) -
# width_q(t-1)| (0 when unavailable). All terms dimensionless except the
# dev/jump terms which are in px.
CONF_EPS = 0.02
CONF_FALLBACK_FACTOR = 0.1
BEST_SEGMENT_Q = 5  # sliding local-q window size for best-segment width


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setup", default="modern_prototype/results/wall_echo_user_setup/wall_echo_setup_user.json")
    p.add_argument("--manifest", default="modern_prototype/experiment_manifest.csv")
    p.add_argument("--prompt-config", default="modern_prototype/prompt_config_multipoint.json")
    p.add_argument("--source-root", default="./videos")
    p.add_argument("--output-dir", default="modern_prototype/results/wall_echo_axis_surface")
    p.add_argument("--guide-tracks", default="modern_prototype/results/wall_echo_surface/wall_echo_surface_qtime_tracks.csv.gz",
                   help="first-pass q-time tracks used to estimate the per-video wall-axis guide")
    p.add_argument("--search-radius-px", type=float, default=14.0,
                   help="override setup search radius for BOTH walls when >0; <=0 keeps the setup value")
    p.add_argument("--guide-min-points", type=int, default=5,
                   help="minimum non-fallback positive-score q positions required for a per-frame guide fit")
    p.add_argument("--guide-quality-min", type=float, default=0.10,
                   help="diagnostic threshold for a wall guide to be considered reliable")
    p.add_argument("--guide-slope-tolerance", type=float, default=0.15,
                   help="absolute slope difference below which two reliable wall guides are called consistent")
    p.add_argument("--roi-half-width-px", type=float, default=15.0,
                   help="half-width of the along-vessel ROI in px")
    p.add_argument("--roi-step-px", type=float, default=2.0,
                   help="spacing between parallel transects in px")
    p.add_argument("--time-stride", type=int, default=3,
                   help="analyse every Nth frame inside each cluster window")
    p.add_argument("--pad-frames", type=int, default=30,
                   help="frames of context padding around each cluster")
    p.add_argument("--max-candidates", type=int, default=4,
                   help="max near/far echo-pair candidates kept per profile per wall")
    # Temporal DP weights (per-q, across frames) — weak on purpose.
    p.add_argument("--move-weight", type=float, default=0.08,
                   help="temporal DP weight on near/far midpoint movement")
    p.add_argument("--width-weight", type=float, default=0.02,
                   help="temporal DP weight on wall-pair width change")
    p.add_argument("--sep-weight", type=float, default=0.02,
                   help="temporal DP weight on per-wall echo separation change")
    # Spatial DP weights (per frame, across q) — scaled by 1/roi_step_px.
    p.add_argument("--spatial-position-weight", type=float, default=0.4,
                   help="spatial DP weight on near/far midpoint movement along q")
    p.add_argument("--spatial-width-weight", type=float, default=0.25,
                   help="spatial DP weight on wall-pair width change along q")
    p.add_argument("--spatial-sep-weight", type=float, default=0.05,
                   help="spatial DP weight on per-wall echo separation change along q")
    p.add_argument("--coupling-weight", type=float, default=0.1,
                   help="iterated conditional coupling: weight on squared deviation "
                        "of candidate near/far midpoints from the other pass's solution")
    p.add_argument("--iterations", type=int, default=2,
                   help="alternating temporal/spatial DP rounds (>=1)")
    # Candidate scoring.
    p.add_argument("--anchor-weight", type=float, default=0.2,
                   help="candidate score penalty per unit midpoint error vs the "
                        "nominal transect endpoint (replaces old fixed 1.3)")
    p.add_argument("--bracket-bonus", type=float, default=0.0,
                   help="candidate score bonus when the pair brackets the nominal "
                        "endpoint (default 0: endpoint no longer dominates)")
    p.add_argument("--brightness-weight", type=float, default=0.8,
                   help="candidate score reward weight on peak brightness evidence "
                        "(mean peak intensity / ROI p95 reference, clipped [0,1])")
    p.add_argument("--fallback-cost", type=float, default=1.5,
                   help="extra emission cost per fallback wall candidate")
    # Detection gate (applied to the primary surface solution).
    p.add_argument("--min-evidence-fraction", type=float, default=0.5,
                   help="detection gate: minimum fraction of q with no fallback wall")
    p.add_argument("--min-mean-min-score", type=float, default=0.0,
                   help="detection gate: minimum mean over non-fallback q of min(near_score, far_score)")
    p.add_argument("--max-spatial-mad-px", type=float, default=3.0,
                   help="detection gate: maximum spatial MAD of non-fallback q widths")
    return p.parse_args()


def q_values_for(args):
    half, step = float(args.roi_half_width_px), float(args.roi_step_px)
    q = np.arange(-half, half + 0.5 * step, step)
    if q.size == 0 or abs(q[-1] - half) > 1e-9:
        q = np.append(q, half)
    return q


def theil_sen_line(q, t):
    """Robust slope/intercept for t = a*q + b using all-pairs Theil-Sen.

    Returns dict with slope, intercept and residuals, or None when the fit is
    degenerate. No sklearn dependency; q-position counts here are small (the
    ROI has ~16 transects), so the exact pairwise median is cheap.
    """
    q = np.asarray(q, float)
    t = np.asarray(t, float)
    ok = np.isfinite(q) & np.isfinite(t)
    q, t = q[ok], t[ok]
    n = int(q.size)
    if n < 3 or float(np.ptp(q)) <= 0.0:
        return None
    iu = np.triu_indices(n, 1)
    dq = q[iu[0]] - q[iu[1]]
    dt = t[iu[0]] - t[iu[1]]
    good = dq != 0.0
    if not np.any(good):
        return None
    slopes = dt[good] / dq[good]
    if not np.isfinite(slopes).any():
        return None
    a = float(np.median(slopes[np.isfinite(slopes)]))
    b = float(np.median(t - a * q))
    resid = t - (a * q + b)
    return {"slope": a, "intercept": b, "residual": resid, "n_points": n}


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def estimate_axis_guides(tracks_path, args):
    """Estimate per-video near/far wall-axis slopes from first-pass tracks.

    For every (video, frame) the non-fallback positions with positive wall
    score are fitted as wall_midpoint_t = a*q + b by Theil-Sen. Frame slopes
    are aggregated per video/wall by median; coverage, mean score, residual
    and slope dispersion are retained for a transparent quality score.
    """
    tracks_path = Path(tracks_path)
    usecols = ["video", "cluster_id", "frame_idx", "q_offset_px",
               "near_midpoint_px", "far_midpoint_px", "near_score", "far_score",
               "near_fallback", "far_fallback"]
    df = pd.read_csv(tracks_path, usecols=usecols)
    wall_rows = []
    frame_rows = []
    for video, g in df.groupby("video", sort=False):
        frame_q_total = g.groupby(["cluster_id", "frame_idx"], sort=False)["q_offset_px"].nunique().to_dict()
        n_frames_total = int(len(frame_q_total))
        for wall in ("near", "far"):
            mid_col, score_col = f"{wall}_midpoint_px", f"{wall}_score"
            fb_col = f"{wall}_fallback"
            fb = g[fb_col].astype(str).str.lower().isin(["true", "1"])
            used = ((~fb)
                    & (g[score_col] > 0.0)
                    & np.isfinite(g[mid_col])
                    & np.isfinite(g["q_offset_px"]))
            du = g.loc[used]
            fits = []
            for (_cid, _fid), fg in du.groupby(["cluster_id", "frame_idx"], sort=False):
                fit = theil_sen_line(fg["q_offset_px"].to_numpy(float),
                                     fg[mid_col].to_numpy(float))
                if fit is None or fit["n_points"] < int(args.guide_min_points):
                    continue
                resid = fit["residual"]
                mad = float(np.median(np.abs(resid))) if resid.size else np.nan
                rmse = float(np.sqrt(np.mean(resid ** 2))) if resid.size else np.nan
                mean_score = float(fg[score_col].mean())
                total_q = float(frame_q_total.get((_cid, _fid), fit["n_points"]))
                q_cov = fit["n_points"] / max(total_q, 1.0)
                # Per-frame quality is diagnostic only; the video-level quality
                # below uses aggregated coverage/score/residual/stability.
                fq = (q_cov * _clip01(mean_score / 2.0)
                      / ((1.0 + mad) ** 1.5))
                rec = {
                    "video": video, "wall": wall, "cluster_id": int(_cid),
                    "frame_idx": int(_fid), "slope": fit["slope"],
                    "intercept": fit["intercept"], "n_points": fit["n_points"],
                    "q_coverage": float(q_cov), "mean_wall_score": mean_score,
                    "residual_mad_px": mad, "residual_rmse_px": rmse,
                    "frame_quality": float(fq),
                }
                fits.append(rec)
                frame_rows.append(rec)
            n_fit = len(fits)
            if n_fit:
                slopes = np.array([r["slope"] for r in fits], float)
                slope = float(np.median(slopes))
                slope_mad = float(np.median(np.abs(slopes - slope)))
                intercepts = np.array([r["intercept"] for r in fits], float)
                mads = np.array([r["residual_mad_px"] for r in fits], float)
                rmses = np.array([r["residual_rmse_px"] for r in fits], float)
                scores = np.array([r["mean_wall_score"] for r in fits], float)
                qc = np.array([r["q_coverage"] for r in fits], float)
                fq = np.array([r["frame_quality"] for r in fits], float)
                coverage = n_fit / max(n_frames_total, 1)
                mean_score = float(np.mean(scores))
                residual = float(np.median(mads[np.isfinite(mads)])) if np.isfinite(mads).any() else np.nan
                score_factor = _clip01(mean_score / 2.0)
                residual_factor = 1.0 / ((1.0 + residual) ** 1.5) if np.isfinite(residual) else 0.0
                stability_factor = 1.0 / (1.0 + slope_mad)
                quality = float(coverage * score_factor * residual_factor * stability_factor)
                row = {
                    "video": video, "wall": wall,
                    "slope": slope, "intercept": float(np.median(intercepts)),
                    "n_frames_total": n_frames_total, "n_frames_fit": n_fit,
                    "coverage_fraction": float(coverage),
                    "mean_points_per_frame": float(np.mean([r["n_points"] for r in fits])),
                    "mean_q_coverage": float(np.mean(qc)),
                    "mean_wall_score": mean_score,
                    "median_wall_score": float(np.median(scores)),
                    "residual_mad_px": residual,
                    "residual_rmse_px": float(np.median(rmses[np.isfinite(rmses)])) if np.isfinite(rmses).any() else np.nan,
                    "slope_mad": slope_mad,
                    "slope_iqr": float(np.subtract(*np.percentile(slopes, [75, 25]))) if n_fit else np.nan,
                    "score_factor": float(score_factor),
                    "residual_factor": float(residual_factor),
                    "stability_factor": float(stability_factor),
                    "mean_frame_quality": float(np.mean(fq)),
                    "guide_quality": quality,
                    "guide_reliable": bool(quality >= float(args.guide_quality_min)),
                }
            else:
                row = {
                    "video": video, "wall": wall, "slope": np.nan, "intercept": np.nan,
                    "n_frames_total": n_frames_total, "n_frames_fit": 0,
                    "coverage_fraction": 0.0, "mean_points_per_frame": np.nan,
                    "mean_q_coverage": np.nan, "mean_wall_score": np.nan,
                    "median_wall_score": np.nan, "residual_mad_px": np.nan,
                    "residual_rmse_px": np.nan, "slope_mad": np.nan, "slope_iqr": np.nan,
                    "score_factor": 0.0, "residual_factor": 0.0,
                    "stability_factor": 0.0, "mean_frame_quality": 0.0,
                    "guide_quality": 0.0, "guide_reliable": False,
                }
            wall_rows.append(row)

    # Select the better wall per video. Reliable walls with similar slopes are
    # flagged consistent; selection still uses the higher transparent quality.
    selected_rows = []
    by_video = {}
    for row in wall_rows:
        by_video.setdefault(row["video"], {})[row["wall"]] = row
    for video, walls in by_video.items():
        near, far = walls.get("near"), walls.get("far")
        cands = [r for r in (near, far) if r is not None and np.isfinite(r["slope"])]
        if not cands:
            sel = {"video": video, "selected_wall": "none", "selected_slope": 0.0,
                   "applied_slope": 0.0,
                   "selected_quality": 0.0, "guide_reliable": False,
                   "selection_reason": "no_guide_frames", "slope_difference": np.nan,
                   "slopes_consistent": False}
        else:
            best = max(cands, key=lambda r: (r["guide_quality"], r["coverage_fraction"], r["mean_wall_score"]))
            other = far if best is near else near
            both_rel = bool(best["guide_reliable"] and other is not None and other["guide_reliable"])
            slope_diff = (abs(best["slope"] - other["slope"])
                          if other is not None and np.isfinite(other["slope"]) else np.nan)
            consistent = bool(both_rel and np.isfinite(slope_diff)
                              and slope_diff <= float(args.guide_slope_tolerance))
            reliable = bool(best["guide_quality"] >= float(args.guide_quality_min))
            if not reliable:
                reason = "best_below_quality_threshold"
            elif other is None or not other["guide_reliable"]:
                reason = "higher_quality_only_reliable_wall"
            elif consistent:
                reason = "higher_quality_consistent_slopes"
            else:
                reason = "higher_quality_inconsistent_slopes"
            sel = {"video": video, "selected_wall": best["wall"],
                   "selected_slope": float(best["slope"]),
                   "applied_slope": float(best["slope"]) if reliable else 0.0,
                   "selected_quality": float(best["guide_quality"]),
                   "guide_reliable": reliable,
                   "selection_reason": reason,
                   "slope_difference": float(slope_diff) if np.isfinite(slope_diff) else np.nan,
                   "slopes_consistent": consistent}
        sel.update({
            "near_slope": near["slope"] if near else np.nan,
            "far_slope": far["slope"] if far else np.nan,
            "near_quality": near["guide_quality"] if near else np.nan,
            "far_quality": far["guide_quality"] if far else np.nan,
        })
        selected_rows.append(sel)
        by_video[video]["selected"] = sel
    return pd.DataFrame(wall_rows), pd.DataFrame(selected_rows), by_video, pd.DataFrame(frame_rows)


def write_axis_guide_outputs(outdir, wall_df, selected_df, by_video):
    """Write wall_echo_axis_guides.csv/.json diagnostics."""
    outdir = Path(outdir)
    wall_cols = [c for c in wall_df.columns if c not in {"video", "wall"}]
    sel_export = selected_df.copy()
    sel_export.insert(1, "wall", "selected")
    # Align selected rows to the per-wall schema where names coincide.
    rename = {"selected_slope": "slope", "selected_quality": "guide_quality"}
    sel_export = sel_export.rename(columns=rename)
    for c in wall_cols:
        if c not in sel_export.columns:
            sel_export[c] = np.nan
    csv_df = pd.concat([wall_df, sel_export], ignore_index=True, sort=False)
    csv_df.to_csv(outdir / "wall_echo_axis_guides.csv", index=False)

    videos = {}
    for video, walls in by_video.items():
        entry = {"near": walls.get("near", {}), "far": walls.get("far", {}),
                 "selected": walls.get("selected", {})}
        entry["slopes_consistent"] = bool(walls.get("selected", {}).get("slopes_consistent", False))
        videos[video] = entry
    payload = {"schema_version": 1,
               "guide_model": "per-frame Theil-Sen slope of wall_midpoint_t vs q_offset_px; per-video/wall median slope",
               "quality_model": "coverage_fraction * clip(mean_wall_score/2,0,1) * (1+residual_mad_px)^-1.5 * (1+slope_mad)^-1",
               "videos": videos}
    (outdir / "wall_echo_axis_guides.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8")


def corrected_axis_geometry(cfg, slope):
    """Rotate analysis coordinates (not image pixels) by the guide slope.

    u0 is the user transect direction; v0 is its perpendicular nominal
    along-vessel direction. For wall midpoint t = a*q + b the wall tangent is
    v0 + a*u0, so v = normalize(v0 + a*u0) and u_rot = (v_y, -v_x), oriented
    to keep dot(u_rot, u0) > 0. Endpoints are rebuilt at the centre of the
    user transect using the original endpoint offsets projected onto u_rot.
    """
    x1, y1, x2, y2 = (float(cfg[k]) for k in ("x1", "y1", "x2", "y2"))
    dx, dy = x2 - x1, y2 - y1
    length0 = float(np.hypot(dx, dy))
    ux, uy = dx / length0, dy / length0
    u0 = np.array([ux, uy], float)
    v0 = np.array([-uy, ux], float)
    a = float(slope) if np.isfinite(slope) else 0.0
    v_raw = v0 + a * u0
    v = v_raw / float(np.linalg.norm(v_raw))
    u_rot = np.array([v[1], -v[0]], float)
    if float(np.dot(u_rot, u0)) < 0.0:
        u_rot = -u_rot

    def signed_angle(a_vec, b_vec):
        return float(np.degrees(np.arctan2(a_vec[0] * b_vec[1] - a_vec[1] * b_vec[0],
                                           np.dot(a_vec, b_vec))))

    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    s1 = float(np.dot(np.array([x1 - cx, y1 - cy]), u_rot))
    s2 = float(np.dot(np.array([x2 - cx, y2 - cy]), u_rot))
    nx1, ny1 = cx + s1 * u_rot[0], cy + s1 * u_rot[1]
    nx2, ny2 = cx + s2 * u_rot[0], cy + s2 * u_rot[1]
    new_cfg = dict(cfg)
    new_cfg.update({"x1": float(nx1), "y1": float(ny1),
                    "x2": float(nx2), "y2": float(ny2)})
    geom = {
        "u0": u0.tolist(), "v0": v0.tolist(), "u_rot": u_rot.tolist(),
        "v_axis": v.tolist(), "slope": a,
        "axis_tilt_deg": float(np.degrees(np.arctan(a))),
        "rotation_deg": signed_angle(u0, u_rot),
        "endpoint_offsets_rot_px": [s1, s2],
        "original_length_px": length0,
        "corrected_length_px": float(np.hypot(nx2 - nx1, ny2 - ny1)),
    }
    return new_cfg, geom


def transect_geometry(cfg, q, qv):
    """Shifted transect endpoints for along-vessel offset q (crop-relative px)."""
    vx, vy = qv
    return (float(cfg["x1"]) + q * vx, float(cfg["y1"]) + q * vy,
            float(cfg["x2"]) + q * vx, float(cfg["y2"]) + q * vy)


def enumerate_candidates_surface(ts, intensity, centre, radius, min_sep, max_sep,
                                 max_candidates, anchor_weight, bracket_bonus,
                                 brightness_weight, roi_ref):
    """Candidate bright-echo pairs for one wall — adapted copy of
    run_wall_echo_ridge.enumerate_candidates with anchor-released scoring and
    brightness evidence.

    score = prominence_score + 0.8*contrast_score
            + bracket_bonus * [centre inside pair]
            - anchor_weight * midpoint_error          (was fixed 1.3)
            - 0.25 * separation_error
            + brightness_weight * brightness_evidence

    brightness_evidence = clip(mean(intensity at the two peaks) / roi_ref, 0, 1)
    where roi_ref is the per-frame p95 of all sampled profile intensities
    pooled over q. Diagnostic components (prominence/contrast/midpoint error,
    peak_mean_intensity, brightness_ratio, brightness_evidence) are stored in
    each candidate dict. Fallback candidates get score -1 and zero brightness.
    """
    dynamic = max(float(intensity.max() - intensity.min()), 1.0)
    prominence = max(2.0, dynamic * 0.03)
    peaks, props = find_peaks(intensity, prominence=prominence, distance=4)
    idxs = [i for i, p in enumerate(peaks) if abs(ts[p] - centre) <= radius]
    ref = max(float(roi_ref), 1e-6)
    scored = []
    for ia in idxs:
        for ib in idxs:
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
            midpoint_error = abs(midpoint - centre) / max(radius, 1e-6)
            separation_error = abs(separation - 8.0) / 8.0
            bracket = bracket_bonus if x0 <= centre <= x1 else 0.0
            peak_mean = float(0.5 * (intensity[pa] + intensity[pb]))
            brightness_ratio = peak_mean / ref
            brightness_evidence = float(np.clip(brightness_ratio, 0.0, 1.0))
            score = (prominence_score + 0.8 * contrast_score + bracket
                     - anchor_weight * midpoint_error - 0.25 * separation_error
                     + brightness_weight * brightness_evidence)
            scored.append({
                "score": float(score), "midpoint": midpoint,
                "outer_peak": x0, "inner_peak": x1,
                "wall_peak_separation_px": separation,
                "prominence_score": prominence_score, "contrast_score": contrast_score,
                "midpoint_error_px": abs(midpoint - centre),
                "peak_mean_intensity": peak_mean,
                "brightness_ratio": float(brightness_ratio),
                "brightness_evidence": brightness_evidence,
                "fallback": False,
            })
    scored.sort(key=lambda c: c["score"], reverse=True)
    kept = []
    for c in scored:
        if all(abs(c["midpoint"] - k["midpoint"]) > 1.0 for k in kept):
            kept.append(c)
        if len(kept) >= max_candidates:
            break
    if len(kept) < max_candidates:
        sep_fb = float(np.clip(8.0, min_sep, max_sep))
        for off in (-4.0, -2.0, 0.0, 2.0, 4.0):
            if len(kept) >= max_candidates:
                break
            mid = centre + off
            if any(abs(mid - k["midpoint"]) <= 1.0 for k in kept):
                continue
            kept.append({
                "score": -1.0, "midpoint": float(mid),
                "outer_peak": float(mid - sep_fb / 2.0), "inner_peak": float(mid + sep_fb / 2.0),
                "wall_peak_separation_px": sep_fb,
                "prominence_score": 0.0, "contrast_score": 0.0,
                "midpoint_error_px": abs(off),
                "peak_mean_intensity": 0.0, "brightness_ratio": 0.0,
                "brightness_evidence": 0.0,
                "fallback": True,
            })
    return kept


def fallback_wall(centre, min_sep, max_sep):
    """Single fallback candidate used when profile sampling fails outright."""
    sep_fb = float(np.clip(8.0, min_sep, max_sep))
    return [{
        "score": -1.0, "midpoint": float(centre),
        "outer_peak": float(centre - sep_fb / 2.0), "inner_peak": float(centre + sep_fb / 2.0),
        "wall_peak_separation_px": sep_fb,
        "prominence_score": 0.0, "contrast_score": 0.0,
        "midpoint_error_px": 0.0,
        "peak_mean_intensity": 0.0, "brightness_ratio": 0.0,
        "brightness_evidence": 0.0,
        "fallback": True,
    }]


def frame_q_candidates(gray, cfg, q_values, qv, args,
                       near_centers=None, far_centers=None):
    """Two-phase per-frame candidate enumeration.

    Phase 1 samples every q transect profile. Phase 2 computes the robust ROI
    brightness reference (p95 of all sampled intensities pooled over q) and
    enumerates near/far candidates per q with the modified scoring rule.
    Profile failures degrade to single fallback walls.

    By default near/far search centres are the nominal transect endpoints
    (0 and length). Optional per-q centre arrays implement a temporal-prior
    tracking mode: both evidence candidates and fallback placeholders are
    centred on the supplied positions while the search radius stays local.

    Returns list over q of (near_list, far_list).
    """
    override_radius = float(getattr(args, "search_radius_px", 0.0) or 0.0)
    radius = override_radius if override_radius > 0.0 else float(cfg.get("search_radius_px", 9.0))
    min_sep = float(cfg.get("min_wall_separation_px", 4.0))
    max_sep = float(cfg.get("max_wall_separation_px", 18.0))
    max_c = int(args.max_candidates)
    ext = float(cfg.get("extension_px", 22.0))
    x1, y1, x2, y2 = (float(cfg[k]) for k in ("x1", "y1", "x2", "y2"))
    length0 = float(np.hypot(x2 - x1, y2 - y1))
    profiles = []
    for q in q_values:
        ax1, ay1, ax2, ay2 = transect_geometry(cfg, float(q), qv)
        try:
            ts, intensity, length = sample_profile(gray, ax1, ay1, ax2, ay2, ext, 6.0, 1.0)
        except Exception:
            ts = np.linspace(-ext, length0 + ext, int((length0 + 2 * ext) * 6.0) + 1)
            intensity = np.zeros_like(ts)
            length = length0
        profiles.append((ts, intensity, float(length)))
    pooled = np.concatenate([p[1] for p in profiles]) if profiles else np.zeros(1)
    roi_ref = float(np.percentile(pooled, 95.0)) if pooled.size else 0.0
    if not np.isfinite(roi_ref) or roi_ref <= 0.0:
        roi_ref = 1.0
    out = []
    for qi, (ts, intensity, length) in enumerate(profiles):
        near_centre = 0.0
        far_centre = float(length)
        if near_centers is not None and qi < len(near_centers) and np.isfinite(near_centers[qi]):
            near_centre = float(near_centers[qi])
        if far_centers is not None and qi < len(far_centers) and np.isfinite(far_centers[qi]):
            far_centre = float(far_centers[qi])
        try:
            near = enumerate_candidates_surface(
                ts, intensity, near_centre, radius, min_sep, max_sep, max_c,
                args.anchor_weight, args.bracket_bonus, args.brightness_weight, roi_ref)
            far = enumerate_candidates_surface(
                ts, intensity, far_centre, radius, min_sep, max_sep, max_c,
                args.anchor_weight, args.bracket_bonus, args.brightness_weight, roi_ref)
        except Exception:
            near = fallback_wall(near_centre, min_sep, max_sep)
            far = fallback_wall(far_centre, min_sep, max_sep)
        out.append((near, far))
    return out


def build_states(near_list, far_list, fallback_cost):
    """near x far candidates -> DP states.

    Feature vector: [near_mid, far_mid, width, near_sep, far_sep] — each state
    implicitly contains four echo peaks (near outer/inner, far inner/outer).
    Emission is lower-is-better: -(near.score+far.score) + fallback_cost per
    fallback wall.
    """
    feats, emis, meta = [], [], []
    for ni, nc in enumerate(near_list):
        for fi, fc in enumerate(far_list):
            mn, mf = nc["midpoint"], fc["midpoint"]
            feats.append([mn, mf, mf - mn,
                          nc["wall_peak_separation_px"], fc["wall_peak_separation_px"]])
            emis.append(-(nc["score"] + fc["score"])
                        + fallback_cost * (nc["fallback"] + fc["fallback"]))
            meta.append((ni, fi))
    return np.asarray(feats, float), np.asarray(emis, float), meta


def spatial_trans_cost(prev_feat, cur_feat, pw, ww, sw, scale):
    """Transition cost matrix between states of adjacent q positions."""
    d = cur_feat[None, :, :] - prev_feat[:, None, :]
    return (pw * (d[:, :, 0] ** 2 + d[:, :, 1] ** 2)
            + ww * d[:, :, 2] ** 2
            + sw * (d[:, :, 3] ** 2 + d[:, :, 4] ** 2)) * scale


def temporal_trans_cost(prev_feat, cur_feat, mw, ww, sw, scale):
    """Transition cost matrix between states of adjacent frames (same q)."""
    return spatial_trans_cost(prev_feat, cur_feat, mw, ww, sw, scale)


def coupled_emission(feats, emis, ref, coupling_weight):
    """Base emission plus optional iterated-conditional coupling term.

    ref = (near_mid_ref, far_mid_ref) from the other pass's solution, or None /
    non-finite. Adds coupling_weight * [(dnear_mid)^2 + (dfar_mid)^2].
    """
    if ref is None or coupling_weight == 0.0:
        return emis
    rn, rf = ref
    if not (np.isfinite(rn) and np.isfinite(rf)):
        return emis
    return emis + coupling_weight * ((feats[:, 0] - rn) ** 2 + (feats[:, 1] - rf) ** 2)


def spatial_pass(states, args, couple_ref=None):
    """Viterbi DP across q independently per frame.

    states[t][q] = (feats, emis, meta). couple_ref[t][q] = (near_mid, far_mid)
    of the temporal solution (or NaN) for iterated coupling. Transition costs
    are scaled by 1/roi_step_px so they stay comparable to step=1 costs.
    Returns sol[t, q] = chosen state index.
    """
    n_t = len(states)
    n_q = len(states[0]) if n_t else 0
    scale = 1.0 / max(float(args.roi_step_px), 1e-6)
    pw = args.spatial_position_weight
    ww = args.spatial_width_weight
    sw = args.spatial_sep_weight
    sol = np.zeros((n_t, n_q), dtype=int)
    for t in range(n_t):
        emises = []
        for q in range(n_q):
            ref = couple_ref[t, q] if couple_ref is not None else None
            emises.append(coupled_emission(states[t][q][0], states[t][q][1],
                                           ref, args.coupling_weight))
        dp = emises[0].copy()
        backs = []
        for q in range(1, n_q):
            trans = spatial_trans_cost(states[t][q - 1][0], states[t][q][0],
                                       pw, ww, sw, scale)
            total = dp[:, None] + trans + emises[q][None, :]
            backs.append(np.argmin(total, axis=0))
            dp = np.min(total, axis=0)
        idx = int(np.argmin(dp))
        sol[t, -1] = idx
        for q in range(n_q - 1, 0, -1):
            idx = int(backs[q - 1][idx])
            sol[t, q - 1] = idx
    return sol


def temporal_pass_q(frame_ids, q_states, args, ref=None):
    """Viterbi DP across frames for ONE q transect.

    q_states[t] = (feats, emis, meta). ref[t] = (near_mid, far_mid) of the
    spatial solution for coupling (or None). Transition penalties are scaled
    by frame_gap / time_stride as in run_wall_echo_spacetime.py. Returns the
    list of chosen state indices per frame.
    """
    mw, ww, sw = args.move_weight, args.width_weight, args.sep_weight
    stride = max(int(args.time_stride), 1)
    n = len(q_states)
    emises = [coupled_emission(q_states[t][0], q_states[t][1],
                               ref[t] if ref is not None else None,
                               args.coupling_weight)
              for t in range(n)]
    dp = emises[0].copy()
    backs = []
    for t in range(1, n):
        gap = frame_ids[t] - frame_ids[t - 1]
        scale = gap / stride
        trans = temporal_trans_cost(q_states[t - 1][0], q_states[t][0],
                                    mw, ww, sw, scale)
        total = dp[:, None] + trans + emises[t][None, :]
        backs.append(np.argmin(total, axis=0))
        dp = np.min(total, axis=0)
    chosen = [0] * n
    chosen[-1] = int(np.argmin(dp))
    for t in range(n - 1, 0, -1):
        chosen[t - 1] = int(backs[t - 1][chosen[t]])
    return chosen


def solve_cluster(frame_ids, per_frame_nf, args):
    """Hierarchical spatial-temporal optimisation for one cluster.

    per_frame_nf[t] = list over q of (near_list, far_list). Returns
    (records, temporal_only) where records[t][q] is the per-position output
    dict built from the final spatially consistent solution, and
    temporal_only holds per-(t,q) width/fallback arrays from the first
    (uncoupled) temporal pass for comparison.
    """
    n_t = len(frame_ids)
    n_q = len(per_frame_nf[0]) if per_frame_nf else 0
    states = [[build_states(nl, fl, args.fallback_cost)
               for nl, fl in frame] for frame in per_frame_nf]

    spatial_sol = None       # (n_t, n_q) state indices — primary output
    temporal_sol = None      # list over q of [state idx per t]
    temporal_only_sol = None  # first temporal pass: no spatial coupling
    n_iter = max(int(args.iterations), 1)
    for it in range(n_iter):
        # Temporal pass per q, coupled to the previous spatial solution.
        temporal_sol = []
        for qi in range(n_q):
            ref = None
            if spatial_sol is not None:
                ref = np.array([
                    states[t][qi][0][spatial_sol[t, qi], :2] for t in range(n_t)
                ])
            temporal_sol.append(temporal_pass_q(
                frame_ids, [states[t][qi] for t in range(n_t)], args, ref))
        if it == 0:
            # First temporal pass ran with spatial_sol=None -> uncoupled
            # temporal-only baseline kept for comparison columns.
            temporal_only_sol = [list(s) for s in temporal_sol]
        # Spatial pass per frame, coupled to the fresh temporal solution.
        tref = np.full((n_t, n_q, 2), np.nan)
        for qi in range(n_q):
            for t in range(n_t):
                tref[t, qi] = states[t][qi][0][temporal_sol[qi][t], :2]
        spatial_sol = spatial_pass(states, args, tref)

    # Per-(t,q) records from the final spatially consistent solution.
    records = []
    for t in range(n_t):
        row = []
        for qi in range(n_q):
            feats, emis, meta = states[t][qi]
            si = int(spatial_sol[t, qi])
            ni, fi = meta[si]
            nc = per_frame_nf[t][qi][0][ni]
            fc = per_frame_nf[t][qi][1][fi]
            mn, mf = float(feats[si, 0]), float(feats[si, 1])
            # Temporal-only comparison: width/fallback from uncoupled pass.
            tsi = int(temporal_only_sol[qi][t])
            tni, tfi = states[t][qi][2][tsi]
            tnc = per_frame_nf[t][qi][0][tni]
            tfc = per_frame_nf[t][qi][1][tfi]
            t_feats = states[t][qi][0]
            row.append({
                "near_midpoint": mn, "far_midpoint": mf,
                "echo_width_px": mf - mn,
                # Four echo peaks: near outer/inner (t increasing), far
                # inner/outer (lumen-facing far peak is the smaller-t one).
                "near_outer_peak_px": float(nc["outer_peak"]),
                "near_inner_peak_px": float(nc["inner_peak"]),
                "far_inner_peak_px": float(fc["outer_peak"]),
                "far_outer_peak_px": float(fc["inner_peak"]),
                "near_wall_peak_separation_px": float(nc["wall_peak_separation_px"]),
                "far_wall_peak_separation_px": float(fc["wall_peak_separation_px"]),
                "near_score": float(nc["score"]), "far_score": float(fc["score"]),
                "near_fallback": bool(nc["fallback"]),
                "far_fallback": bool(fc["fallback"]),
                "near_brightness_evidence": float(nc.get("brightness_evidence", 0.0)),
                "far_brightness_evidence": float(fc.get("brightness_evidence", 0.0)),
                "emission_cost": float(emis[si]),
                "temporal_only_width_px": float(t_feats[tsi, 1] - t_feats[tsi, 0]),
                "temporal_only_fallback": bool(tnc["fallback"] or tfc["fallback"]),
            })
        records.append(row)

    # Confidence weights per (t,q) — transparent component formula.
    W = np.array([[records[t][q]["echo_width_px"] for q in range(n_q)]
                  for t in range(n_t)])
    fb = np.array([[records[t][q]["near_fallback"] or records[t][q]["far_fallback"]
                    for q in range(n_q)] for t in range(n_t)])
    minsc = np.array([[min(records[t][q]["near_score"], records[t][q]["far_score"])
                       for q in range(n_q)] for t in range(n_t)])
    for t in range(n_t):
        w_t = W[t]
        ok = ~fb[t] & np.isfinite(w_t)
        ref_w = float(np.median(w_t[ok])) if ok.any() else (
            float(np.median(w_t[np.isfinite(w_t)])) if np.isfinite(w_t).any() else np.nan)
        for q in range(n_q):
            r = records[t][q]
            spat_dev = abs(r["echo_width_px"] - ref_w) if np.isfinite(ref_w) else 0.0
            if t > 0 and np.isfinite(W[t - 1, q]) and np.isfinite(r["echo_width_px"]):
                temp_jump = abs(r["echo_width_px"] - W[t - 1, q])
            else:
                temp_jump = 0.0
            fb_factor = CONF_FALLBACK_FACTOR if (r["near_fallback"] or r["far_fallback"]) else 1.0
            conf = ((CONF_EPS + max(minsc[t, q], 0.0)) * fb_factor
                    / ((1.0 + spat_dev) * (1.0 + temp_jump)))
            r["q_min_wall_score"] = float(minsc[t, q])
            r["q_spatial_dev_px"] = float(spat_dev)
            r["q_temporal_jump_px"] = float(temp_jump)
            r["q_confidence"] = float(conf)
    return records


def weighted_median(values, weights):
    """Confidence-weighted median: smallest v where cumulative weight >= half
    the total. Returns NaN when no positive-weight finite value exists."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan
    v, w = v[ok], w[ok]
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    return float(v[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(v) - 1)])


def consensus_frame(q_values, q_records):
    """Per-frame surface consensus across q from the spatially consistent
    solution, plus temporal-only diagnostic width."""
    n_q = len(q_records)
    q_arr = np.asarray(q_values, float)
    widths = np.array([r["echo_width_px"] for r in q_records], float)
    confs = np.array([r["q_confidence"] for r in q_records], float)
    near_sc = np.array([r["near_score"] for r in q_records], float)
    far_sc = np.array([r["far_score"] for r in q_records], float)
    t_w = np.array([r["temporal_only_width_px"] for r in q_records], float)
    t_fb = np.array([r["temporal_only_fallback"] for r in q_records], bool)
    qfb = np.array([r["near_fallback"] or r["far_fallback"] for r in q_records], bool)
    nonfb = ~qfb
    ic = int(np.argmin(np.abs(q_arr)))
    center_width = float(widths[ic]) if n_q else np.nan

    if nonfb.any():
        wsel = widths[nonfb]
        median_width = float(np.median(wsel))
        mad = float(np.median(np.abs(wsel - np.median(wsel))))
        width_std = float(np.std(wsel))
        min_scores = np.minimum(near_sc[nonfb], far_sc[nonfb])
        mean_min = float(min_scores.mean())
        min_wall = float(min_scores.min())
        width_source = "nonfallback"
    else:
        median_width = float(np.median(widths)) if n_q else np.nan
        mad = np.nan
        width_std = float(np.std(widths)) if n_q else np.nan
        mean_min = np.nan
        min_wall = np.nan
        width_source = "all_fallback"

    # Confidence-weighted width across all q (fallback q have ~0 weight by
    # construction); falls back to the unweighted median if total weight ~0.
    wmedian = weighted_median(widths, confs)
    if not np.isfinite(wmedian) or float(np.nansum(confs)) <= 1e-9:
        wmedian = median_width
        weight_source = "fallback_unweighted"
    else:
        weight_source = "confidence_weighted"

    # Best local-q segment: sliding window of BEST_SEGMENT_Q consecutive q
    # positions maximising total confidence; width = weighted median inside.
    win = min(BEST_SEGMENT_Q, n_q)
    best_seg_width = np.nan
    best_seg_conf = -np.inf
    best_seg_i = 0
    if win > 0:
        for i in range(0, n_q - win + 1):
            seg_conf = float(np.nansum(confs[i:i + win]))
            if seg_conf > best_seg_conf:
                best_seg_conf = seg_conf
                best_seg_i = i
        seg_w = weighted_median(widths[best_seg_i:best_seg_i + win],
                                confs[best_seg_i:best_seg_i + win])
        best_seg_width = seg_w if np.isfinite(seg_w) else median_width

    # Temporal-only diagnostic: median over non-fallback q of the uncoupled
    # temporal solution.
    t_nonfb = ~t_fb
    if t_nonfb.any():
        temporal_width = float(np.median(t_w[t_nonfb]))
    else:
        temporal_width = float(np.median(t_w)) if n_q else np.nan

    return {
        "surface_center_width_px": center_width,
        "surface_median_width_px": median_width,
        "surface_weighted_width_px": wmedian,
        "surface_best_segment_width_px": best_seg_width,
        "surface_width_std_px": width_std,
        "weight_source": weight_source,
        "temporal_width_px": temporal_width,
        "spatial_mad_px": mad,
        "width_source": width_source,
        "evidence_fraction": float(nonfb.mean()) if n_q else 0.0,
        "n_q_positions": n_q,
        "n_q_nonfallback": int(nonfb.sum()),
        "n_fallback_q": int(qfb.sum()),
        "n_near_fallback": int(sum(r["near_fallback"] for r in q_records)),
        "n_far_fallback": int(sum(r["far_fallback"] for r in q_records)),
        "mean_min_wall_score": mean_min,
        "min_wall_score": min_wall,
        "mean_near_score": float(np.mean(near_sc[nonfb])) if nonfb.any() else np.nan,
        "mean_far_score": float(np.mean(far_sc[nonfb])) if nonfb.any() else np.nan,
        "mean_q_confidence": float(np.mean(confs)) if n_q else np.nan,
        "total_q_confidence": float(np.nansum(confs)) if n_q else 0.0,
    }


def cluster_frame_ids(lo, hi, targets, args):
    """Stride-sampled frames in [lo,hi] plus exact target frames, sorted."""
    stride = max(int(args.time_stride), 1)
    fids = set(range(lo, hi + 1, stride))
    fids.add(int(hi))  # ensure the final cluster window is closed and processed
    fids.update(int(f) for f in targets if lo <= int(f) <= hi)
    return sorted(fids)


def is_example_cluster(video, cid):
    v = video.lower()
    return any(key in v and cid == c for key, c in EXAMPLE_CLUSTERS)


def process_video(video, vrows, cfg, crop, args, q_values, qv, stats, example_store):
    """Decode the video once; analyse each cluster window; return track rows."""
    rel = str(vrows.iloc[0].video_relpath)
    path = Path(args.source_root) / rel
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        stats["missing_videos"].append(video)
        print(f"WARNING: could not open {path}")
        return [], []
    nb_frames = int(vrows.iloc[0].video_nb_frames) if np.isfinite(vrows.iloc[0].video_nb_frames) else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    groups = vrows.groupby("cluster_id")
    cluster_specs = []
    for cid, g in groups:
        lo = max(0, int(g.frame_idx.min()) - args.pad_frames)
        hi = min(nb_frames - 1, int(g.frame_idx.max()) + args.pad_frames)
        if hi < lo:
            continue
        targets = sorted(int(f) for f in g.frame_idx)
        fids = cluster_frame_ids(lo, hi, targets, args)
        if fids:
            cluster_specs.append((int(cid), lo, hi, targets, fids))
    cluster_specs.sort(key=lambda s: s[1])
    for a, b in zip(cluster_specs, cluster_specs[1:]):
        if b[4] and min(b[4]) <= a[2]:
            stats["overlapping_cluster_windows"] += 1
            print(f"WARNING: {video} cluster {b[0]} window overlaps cluster {a[0]}; "
                  f"shared frames analysed under cluster {a[0]} only")
    needed = sorted({f for _c, _l, _h, _t, fids in cluster_specs for f in fids})
    max_needed = needed[-1] if needed else -1
    cur_fids_set = set(cluster_specs[0][4]) if cluster_specs else set()

    cfg_eff = dict(cfg)
    x, y, w, h = [int(v) for v in crop["crop_xywh"]]
    gate = bool(cfg_eff.get("mask_gate"))
    gx0 = float(cfg_eff.get("gate_x0") or np.nan)
    gx1 = float(cfg_eff.get("gate_x1") or np.nan)

    all_rows = []
    consensus_rows = []
    ci = 0
    cur_cache = {}         # frame_idx -> list over q of (near, far)
    idx = 0
    decoded = 0
    while idx <= max_needed and ci < len(cluster_specs):
        _cid, lo, hi, _targets, fids = cluster_specs[ci]
        ok, frame = cap.read()
        if not ok:
            break
        decoded += 1
        if idx in cur_fids_set:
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
                    cur_cache[idx] = frame_q_candidates(gray, cfg_eff, q_values, qv, args)
                except Exception as exc:
                    stats["profile_errors"] += 1
                    if stats["profile_errors"] <= 5:
                        print(f"WARNING: profile failed {video} frame {idx}: {exc}")
            else:
                stats["bad_crops"] += 1
        if idx >= hi:
            cid, _lo, _hi, targets, fids = cluster_specs[ci]
            present = [f for f in fids if f in cur_cache]
            stats["cluster_frames_missing"] += len(fids) - len(present)
            if present:
                per_frame_nf = [cur_cache[f] for f in present]
                records = solve_cluster(present, per_frame_nf, args)
                n_t = len(present)
                n_q = len(q_values)
                ex_key = (video, cid)
                if is_example_cluster(video, cid):
                    widths2d = np.full((n_t, n_q), np.nan)
                    conf2d = np.full((n_t, n_q), np.nan)
                    near2d = np.full((n_t, n_q), np.nan)
                    far2d = np.full((n_t, n_q), np.nan)
                    for t in range(n_t):
                        for qi in range(n_q):
                            r = records[t][qi]
                            widths2d[t, qi] = r["echo_width_px"]
                            conf2d[t, qi] = r["q_confidence"]
                            near2d[t, qi] = r["near_midpoint"]
                            far2d[t, qi] = r["far_midpoint"]
                    example_store[ex_key] = {
                        "q_values": q_values.copy(), "frame_ids": list(present),
                        "widths": widths2d, "confidence": conf2d,
                        "near_mids": near2d, "far_mids": far2d,
                        "target_frames": set(targets),
                    }
                for t, fid in enumerate(present):
                    q_rows = records[t]
                    cons = consensus_frame(q_values, q_rows)
                    cons.update({
                        "video": video, "cluster_id": cid, "frame_idx": int(fid),
                    })
                    consensus_rows.append(cons)
                    for qi, qr in enumerate(q_rows):
                        all_rows.append((
                            video, cid, int(fid), float(q_values[qi]),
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
                        ))
            cur_cache = {}
            ci += 1
            if ci < len(cluster_specs):
                cur_fids_set = set(cluster_specs[ci][4])
        idx += 1
    cap.release()
    stats["frames_decoded"] += decoded
    stats["frames_requested"] += len(needed)
    return all_rows, consensus_rows


def add_temporal_metrics(cons_rows):
    """Attach per-cluster width acceleration/jump to consensus rows in place."""
    df = pd.DataFrame(cons_rows)
    if df.empty:
        return df
    df = df.sort_values(["video", "cluster_id", "frame_idx"]).reset_index(drop=True)
    for _key, g in df.groupby(["video", "cluster_id"], sort=False):
        for col in ("surface_weighted_width_px", "surface_best_segment_width_px"):
            w = g[col].to_numpy(float)
            idxs = g.index.to_numpy()
            accel = np.full(len(g), np.nan)
            jump = np.full(len(g), np.nan)
            for i in range(len(g)):
                if i >= 2 and np.isfinite(w[i]) and np.isfinite(w[i - 1]) and np.isfinite(w[i - 2]):
                    accel[i] = abs(w[i] - 2 * w[i - 1] + w[i - 2])
                if i >= 1 and np.isfinite(w[i]) and np.isfinite(w[i - 1]):
                    jump[i] = abs(w[i] - w[i - 1])
            base = col.replace("surface_", "").replace("_width_px", "")
            df.loc[idxs, f"{base}_width_accel_px"] = accel
            df.loc[idxs, f"{base}_width_jump_px"] = jump
    return df


def write_qtime_examples(outdir, example_store):
    """Heatmaps of width(q,time) for the representative clusters."""
    panels = []
    for video_key, cid in EXAMPLE_CLUSTERS:
        for (video, c), data in example_store.items():
            if c == cid and video_key in video.lower():
                panels.append((video, c, data))
                break
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 5.0), squeeze=False)
    for ax, (video, cid, data) in zip(axes[0], panels):
        q = data["q_values"]
        fids = np.asarray(data["frame_ids"])
        W = data["widths"]  # (time, q)
        extent = [float(q.min()), float(q.max()), float(fids.min()), float(fids.max())]
        ax.imshow(W.T, extent=extent, origin="lower", aspect="auto", cmap="viridis")
        for tf in data["target_frames"]:
            if fids.min() <= tf <= fids.max():
                ax.axhline(float(tf), color="red", lw=0.7, alpha=0.8)
        ax.set_title(f"{video} cluster {cid}\nsurface width(q,time) px; red=target", fontsize=9)
        ax.set_xlabel("along-vessel offset q (px)")
        ax.set_ylabel("frame index")
        cb = fig.colorbar(ax.images[0], ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("echo width (px)", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "wall_echo_axis_surface_qtime_examples.png", dpi=160)
    plt.close(fig)


# Width definitions reported in comparison/summary. "center", "weighted" and
# "best_segment" are the required surface metrics; "median" and "temporal" are
# ungated diagnostics.
WIDTH_DEFS = [
    ("center", "surface_center_width_px", "surface_center_width_px", "center"),
    ("weighted", "surface_weighted_width_px", "surface_weighted_width_px", "weighted"),
    ("best_segment", "surface_best_segment_width_px", "surface_best_segment_width_px", "best_segment"),
    ("median", "surface_median_width_px", "surface_median_width_px", "median"),
    ("temporal", "temporal_width_px", "temporal_width_px", "temporal"),
]


def summary_rows_for(label, g):
    """One summary row: per-width-definition correlations/errors on detected
    rows plus ungated diagnostic MAE/Pearson on all finite rows."""
    det = g[g.detected & np.isfinite(g.manual_pct_dev)]
    row = {"group": label, "n_total": int(len(g)), "n_detected": int(g.detected.sum()),
           "detection_rate": float(g.detected.mean()) if len(g) else np.nan}
    for prefix, col, _wcol, short in WIDTH_DEFS:
        ep = det[f"{prefix}_pct_dev"].to_numpy(float)
        mp = det.manual_pct_dev.to_numpy(float)
        err = ep - mp
        row.update({
            f"pearson_{short}_pct_dev": safe_pearson(ep, mp),
            f"spearman_{short}_pct_dev": safe_spearman(ep, mp),
            f"mae_{short}_pct_dev_pp": float(np.mean(np.abs(err))) if len(det) else np.nan,
            f"median_abs_{short}_pct_dev_error_pp": float(np.median(np.abs(err))) if len(det) else np.nan,
            f"{prefix}_width_mean_px": float(det[col].mean()) if len(det) else np.nan,
        })
        # Ungated diagnostics over all rows with finite values.
        ug = g[np.isfinite(g[f"{prefix}_pct_dev"]) & np.isfinite(g.manual_pct_dev)]
        uep = ug[f"{prefix}_pct_dev"].to_numpy(float)
        ump = ug.manual_pct_dev.to_numpy(float)
        row[f"ungated_pearson_{short}_pct_dev"] = safe_pearson(uep, ump)
        row[f"ungated_mae_{short}_pct_dev_pp"] = (
            float(np.mean(np.abs(uep - ump))) if len(ug) else np.nan)
    row["manual_range_pp"] = float(np.nanmax(det.manual_pct_dev) - np.nanmin(det.manual_pct_dev)) if len(det) else np.nan
    row["n_fallback_targets"] = int((g.n_fallback_q.fillna(0) > 0).sum()) if "n_fallback_q" in g else 0
    row["mean_evidence_fraction"] = float(g.evidence_fraction.mean()) if len(g) else np.nan
    row["mean_spatial_mad_px"] = float(g.spatial_mad_px.mean()) if len(g) else np.nan
    row["mean_q_confidence"] = float(g.mean_q_confidence.mean()) if "mean_q_confidence" in g else np.nan
    return row


def main():
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    setup = json.loads(Path(args.setup).read_text(encoding="utf-8"))
    configs = {v["video"]: v for v in setup["videos"]}
    prompt = json.loads(Path(args.prompt_config).read_text(encoding="utf-8"))
    crops = prompt.get("videos", {})
    manifest = pd.read_csv(args.manifest)
    stats = {"frames_decoded": 0, "frames_requested": 0, "cluster_frames_missing": 0,
             "bad_crops": 0, "profile_errors": 0, "missing_videos": [],
             "skipped_no_config": [], "clusters_processed": 0,
             "overlapping_cluster_windows": 0}
    q_values = q_values_for(args)

    guide_tracks = Path(args.guide_tracks)
    if not guide_tracks.exists():
        raise FileNotFoundError(f"guide tracks not found: {guide_tracks}")
    guide_wall_df, guide_selected_df, guide_by_video, _guide_frame_df = estimate_axis_guides(
        guide_tracks, args)
    write_axis_guide_outputs(outdir, guide_wall_df, guide_selected_df, guide_by_video)

    all_q_rows = []
    all_cons_rows = []
    example_store = {}
    axis_info_by_video = {}
    for video, vrows in manifest.groupby("video", sort=False):
        if video not in configs or video not in crops:
            stats["skipped_no_config"].append(video)
            print(f"WARNING: missing setup/crop config for {video}; skipping")
            continue
        cfg = configs[video]
        selected_guide = guide_by_video.get(video, {}).get("selected", {})
        applied_slope = float(selected_guide.get("applied_slope",
                                                selected_guide.get("selected_slope", 0.0)) or 0.0)
        if not bool(selected_guide.get("guide_reliable", False)):
            applied_slope = 0.0
        cfg_axis, geom = corrected_axis_geometry(cfg, applied_slope)
        qv = geom["v_axis"]  # corrected along-vessel direction; q shifts along it
        q_rows, cons_rows = process_video(video, vrows, cfg_axis, crops[video], args,
                                          q_values, qv, stats, example_store)
        override_radius = float(args.search_radius_px or 0.0)
        axis_info_by_video[video] = {
            "selected_wall": selected_guide.get("selected_wall", "none"),
            "guide_slope": float(geom["slope"]),
            "guide_applied_slope": float(applied_slope),
            "guide_selected_slope": float(selected_guide.get("selected_slope", np.nan)),
            "guide_quality": float(selected_guide.get("selected_quality", np.nan)),
            "guide_reliable": bool(selected_guide.get("guide_reliable", False)),
            "selection_reason": selected_guide.get("selection_reason", ""),
            "slope_difference": selected_guide.get("slope_difference", np.nan),
            "slopes_consistent": bool(selected_guide.get("slopes_consistent", False)),
            "near_slope": selected_guide.get("near_slope", np.nan),
            "far_slope": selected_guide.get("far_slope", np.nan),
            "axis_tilt_deg": float(geom["axis_tilt_deg"]),
            "rotation_deg": float(geom["rotation_deg"]),
            "u0": geom["u0"], "v0": geom["v0"],
            "u_rot": geom["u_rot"], "v_axis": geom["v_axis"],
            "original_length_px": geom["original_length_px"],
            "corrected_length_px": geom["corrected_length_px"],
            "search_radius_px": override_radius if override_radius > 0 else float(cfg_axis.get("search_radius_px", 9.0)),
        }
        all_q_rows.extend(q_rows)
        all_cons_rows.extend(cons_rows)
        stats["clusters_processed"] += int(vrows.cluster_id.nunique())
        print(f"{video}: {len(q_rows)} q-rows, {len(cons_rows)} consensus frames over "
              f"{vrows.cluster_id.nunique()} clusters; axis={selected_guide.get('selected_wall', 'none')} "
              f"slope={applied_slope:.4f}")

    # Per-q space-time surface tracks CSV (gzip: ~200k+ rows).
    cols = ["video", "cluster_id", "frame_idx", "q_offset_px",
            "near_midpoint_px", "far_midpoint_px", "echo_width_px",
            "near_outer_peak_px", "near_inner_peak_px",
            "far_inner_peak_px", "far_outer_peak_px",
            "near_score", "far_score", "near_fallback", "far_fallback",
            "near_wall_peak_separation_px", "far_wall_peak_separation_px",
            "emission_cost", "temporal_only_width_px", "temporal_only_fallback",
            "q_min_wall_score", "q_spatial_dev_px", "q_temporal_jump_px",
            "q_confidence", "near_brightness_evidence", "far_brightness_evidence"]
    tracks_df = pd.DataFrame(all_q_rows, columns=cols)
    tracks_path = outdir / "wall_echo_axis_surface_qtime_tracks.csv.gz"
    tracks_df.to_csv(tracks_path, index=False, compression="gzip")

    # Consensus per processed frame -> target-row comparison.
    cons_df = add_temporal_metrics(all_cons_rows)
    target_lookup = {}
    if not cons_df.empty:
        for r in cons_df.itertuples():
            target_lookup[(r.video, int(r.cluster_id), int(r.frame_idx))] = r

    width_cols = {prefix: col for prefix, col, _w, _s in WIDTH_DEFS}
    rows = []
    for _, r in manifest.iterrows():
        key = (r.video, int(r.cluster_id), int(r.frame_idx))
        hit = target_lookup.get(key)
        axis_info = axis_info_by_video.get(r.video, {})
        row = {
            "video": r.video, "condition": r.condition, "slice_1based": int(r.slice_1based),
            "frame_idx": int(r.frame_idx), "time_s": float(r.time_s), "cluster_id": int(r.cluster_id),
            "surface_center_width_px": np.nan, "surface_median_width_px": np.nan,
            "surface_weighted_width_px": np.nan, "surface_best_segment_width_px": np.nan,
            "temporal_width_px": np.nan,
            "surface_width_std_px": np.nan, "weight_source": "",
            "weighted_width_accel_px": np.nan, "weighted_width_jump_px": np.nan,
            "best_segment_width_accel_px": np.nan, "best_segment_width_jump_px": np.nan,
            "width_source": "", "evidence_fraction": np.nan, "n_q_positions": np.nan,
            "n_q_nonfallback": np.nan, "n_fallback_q": np.nan,
            "n_near_fallback": np.nan, "n_far_fallback": np.nan,
            "mean_min_wall_score": np.nan, "min_wall_score": np.nan,
            "mean_near_score": np.nan, "mean_far_score": np.nan,
            "mean_q_confidence": np.nan, "total_q_confidence": np.nan,
            "spatial_mad_px": np.nan, "detected": False,
            "axis_guide_wall": "", "axis_guide_slope": np.nan,
            "axis_guide_selected_slope": np.nan, "axis_guide_quality": np.nan,
            "axis_guide_reliable": False, "axis_guide_selection_reason": "",
            "axis_guide_slopes_consistent": False, "axis_guide_slope_difference": np.nan,
            "axis_tilt_deg": np.nan, "axis_rotation_deg": np.nan,
            "axis_search_radius_px": np.nan,
        }
        if hit is not None:
            mad = float(hit.spatial_mad_px) if np.isfinite(hit.spatial_mad_px) else np.nan
            detected = bool(
                np.isfinite(hit.surface_weighted_width_px)
                and hit.evidence_fraction >= args.min_evidence_fraction
                and np.isfinite(hit.mean_min_wall_score)
                and hit.mean_min_wall_score >= args.min_mean_min_score
                and np.isfinite(mad) and mad <= args.max_spatial_mad_px
            )
            row.update({
                "surface_center_width_px": hit.surface_center_width_px,
                "surface_median_width_px": hit.surface_median_width_px,
                "surface_weighted_width_px": hit.surface_weighted_width_px,
                "surface_best_segment_width_px": hit.surface_best_segment_width_px,
                "temporal_width_px": hit.temporal_width_px,
                "surface_width_std_px": hit.surface_width_std_px,
                "weight_source": hit.weight_source,
                "weighted_width_accel_px": getattr(hit, "weighted_width_accel_px", np.nan),
                "weighted_width_jump_px": getattr(hit, "weighted_width_jump_px", np.nan),
                "best_segment_width_accel_px": getattr(hit, "best_segment_width_accel_px", np.nan),
                "best_segment_width_jump_px": getattr(hit, "best_segment_width_jump_px", np.nan),
                "width_source": hit.width_source,
                "evidence_fraction": hit.evidence_fraction,
                "n_q_positions": int(hit.n_q_positions),
                "n_q_nonfallback": int(hit.n_q_nonfallback),
                "n_fallback_q": int(hit.n_fallback_q),
                "n_near_fallback": int(hit.n_near_fallback),
                "n_far_fallback": int(hit.n_far_fallback),
                "mean_min_wall_score": hit.mean_min_wall_score,
                "min_wall_score": hit.min_wall_score,
                "mean_near_score": hit.mean_near_score,
                "mean_far_score": hit.mean_far_score,
                "mean_q_confidence": hit.mean_q_confidence,
                "total_q_confidence": hit.total_q_confidence,
                "spatial_mad_px": mad,
                "detected": detected,
            })
        row.update({
            "axis_guide_wall": axis_info.get("selected_wall", ""),
            "axis_guide_slope": axis_info.get("guide_slope", np.nan),
            "axis_guide_selected_slope": axis_info.get("guide_selected_slope", np.nan),
            "axis_guide_quality": axis_info.get("guide_quality", np.nan),
            "axis_guide_reliable": bool(axis_info.get("guide_reliable", False)),
            "axis_guide_selection_reason": axis_info.get("selection_reason", ""),
            "axis_guide_slopes_consistent": bool(axis_info.get("slopes_consistent", False)),
            "axis_guide_slope_difference": axis_info.get("slope_difference", np.nan),
            "axis_tilt_deg": axis_info.get("axis_tilt_deg", np.nan),
            "axis_rotation_deg": axis_info.get("rotation_deg", np.nan),
            "axis_search_radius_px": axis_info.get("search_radius_px", np.nan),
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    for prefix, col, _w, _s in WIDTH_DEFS:
        df[f"{prefix}_pct_dev"] = df.groupby("video")[col].transform(pct_dev)
    manual = load_manual(Path(__file__).resolve().parents[1])
    paired = df.merge(manual, on=["video", "condition", "slice_1based"], how="left", validate="many_to_one")
    for prefix, _col, _w, _s in WIDTH_DEFS:
        paired[f"{prefix}_pct_dev_error_pp"] = paired[f"{prefix}_pct_dev"] - paired.manual_pct_dev
    paired.to_csv(outdir / "wall_echo_axis_surface_comparison.csv", index=False)

    summary = pd.DataFrame([summary_rows_for("all", paired)]
                           + [summary_rows_for(v, g) for v, g in paired.groupby("video")])
    summary.to_csv(outdir / "wall_echo_axis_surface_summary.csv", index=False)

    # Relative-change figure: manual vs surface widths; centre faint.
    videos = list(paired.video.unique())
    fig, axes = plt.subplots(len(videos), 1, figsize=(10, 3.2 * len(videos)))
    if len(videos) == 1:
        axes = [axes]
    for ax, video in zip(axes, videos):
        g = paired[paired.video == video].sort_values("frame_idx")
        ax.plot(g.frame_idx, g.manual_pct_dev, "ko-", lw=1.8, label="manual")
        ax.plot(g.frame_idx, g.center_pct_dev, "o-", color="0.6", lw=0.9, alpha=0.6,
                label="center transect")
        ax.plot(g.frame_idx, g.weighted_pct_dev, "o--", color="#1f77b4", lw=1.6,
                label="surface weighted width")
        ax.plot(g.frame_idx, g.best_segment_pct_dev, "s--", color="#2ca02c", lw=1.2,
                label="surface best-segment width")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.grid(alpha=0.25)
        ax.set_title(video, fontsize=10)
        ax.set_ylabel("within-video deviation (%)")
    axes[-1].set_xlabel("video frame index")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "fig_wall_echo_axis_surface_relative_change.png", dpi=180)
    plt.close(fig)

    write_qtime_examples(outdir, example_store)

    metadata = {
        "arguments": vars(args),
        "method": {
            "approximation": "hierarchical heuristic with ITERATED CONDITIONAL coupling: alternating temporal Viterbi per q transect and spatial Viterbi per frame across q. NOT exact joint spatiotemporal inference; coupling is block-coordinate-descent-flavoured regularisation toward the other pass's midpoints.",
            "geometry": "u_rot = corrected across-vessel transect direction; v_axis = corrected along-vessel direction; transects shifted by q*v_axis. For guide slope a, v_axis = normalize(v0 + a*u0) and u_rot=(v_axis_y,-v_axis_x) oriented dot(u_rot,u0)>0. Image pixels are never rotated; sample_profile still interpolates the original crop. Endpoints preserve the user-transect centre and projected endpoint offsets on u_rot.",
            "axis_guide_estimation": "per video/frame/wall: non-fallback q positions with positive wall score are fitted by Theil-Sen as wall_midpoint_t = a*q + b; per-video/wall slope is the median frame slope. guide_quality = coverage_fraction * clip(mean_wall_score/2,0,1) * (1+residual_mad_px)^-1.5 * (1+slope_mad)^-1. Selected wall is the higher-quality wall; slopes_consistent reports whether reliable near/far slopes differ by <= guide_slope_tolerance. If the selected guide is below guide_quality_min, applied slope is 0.",
            "search_radius": "args.search_radius_px overrides setup search_radius_px for both near and far walls when >0; <=0 retains the per-video setup search_radius_px",
            "frame_selection": "every time_stride-th frame in each padded cluster window plus all exact manifest target frames; temporal transition costs scaled by elapsed_frames/time_stride",
            "candidate_scoring": "adapted copy of run_wall_echo_ridge.enumerate_candidates: prominence + 0.8*contrast + bracket_bonus*[centre in pair] - anchor_weight*midpoint_error - 0.25*separation_error + brightness_weight*brightness_evidence. anchor_weight default 0.2 replaces the old fixed 1.3 endpoint pull; bracket_bonus default 0. brightness_evidence = clip(mean intensity at the two peaks / roi_ref, 0, 1) where roi_ref = p95 of ALL sampled profile intensities pooled over q on that frame.",
            "states": "near_candidate x far_candidate per (frame, q); each state implicitly contains four echo peaks recorded as near_outer/near_inner/far_inner/far_outer",
            "dp_features": "[near_mid, far_mid, width, near_sep, far_sep]",
            "base_emission_cost": "-(near.score+far.score) + fallback_cost*(near.fallback+far.fallback)",
            "temporal_transition_cost": "(frame_gap/time_stride) * (move_weight*(dnear^2+dfar^2) + width_weight*dwidth^2 + sep_weight*(dnear_sep^2+dfar_sep^2))",
            "spatial_transition_cost": "(1/roi_step_px) * (spatial_position_weight*(dnear^2+dfar^2) + spatial_width_weight*dwidth^2 + spatial_sep_weight*(dnear_sep^2+dfar_sep^2)) — scaled so step=2 costs stay comparable to step=1",
            "coupling_cost": "coupling_weight * [(candidate_near_mid - ref_near_mid)^2 + (candidate_far_mid - ref_far_mid)^2] added to emission; temporal pass couples to the latest spatial solution, spatial pass couples to the latest temporal solution; first temporal pass is uncoupled and retained as temporal_only diagnostic",
            "iterations": "alternating (temporal per q) then (spatial per frame) rounds, default 2; final spatially consistent solution is the primary 'surface' output",
            "confidence_formula": f"q_confidence = ({CONF_EPS} + clip(min(near_score,far_score),0,inf)) * fb_factor / ((1+spatial_dev_px)*(1+temporal_jump_px)); fb_factor={CONF_FALLBACK_FACTOR} if either wall is fallback else 1.0; spatial_dev_px=|width_q - median width over non-fallback q same frame|; temporal_jump_px=|width_q(t)-width_q(t-1)| (0 if unavailable). Components q_min_wall_score/q_spatial_dev_px/q_temporal_jump_px/q_confidence are in the tracks CSV.",
            "width_definitions": {
                "surface_center_width_px": "width at q nearest zero",
                "surface_median_width_px": "unweighted median over non-fallback q (diagnostic)",
                "surface_weighted_width_px": "confidence-weighted median across all q; falls back to unweighted median when total confidence ~0 (weight_source column)",
                "surface_best_segment_width_px": f"confidence-weighted median inside the sliding window of {BEST_SEGMENT_Q} consecutive q positions with maximum total confidence",
                "temporal_width_px": "unweighted median over non-fallback q of the first UNCOPLED temporal-only pass (diagnostic)",
            },
            "detection_gate": "surface_weighted_width_px finite AND evidence_fraction >= min_evidence_fraction AND mean_min_wall_score >= min_mean_min_score AND spatial_mad_px <= max_spatial_mad_px (spatial MAD over non-fallback q widths)",
            "width_units": "pixels along transect (far_mid - near_mid); no mm calibration",
            "simplifications": "single transect direction per video; q-shifted parallel profiles approximate along-vessel variation; four-echo state is implicit in near/far candidate pairs, not independent visibility inference; iterated coupling is heuristic, not joint MAP",
        },
        "tracks_file": "wall_echo_axis_surface_qtime_tracks.csv.gz",
        "guide_files": {
            "csv": "wall_echo_axis_guides.csv",
            "json": "wall_echo_axis_guides.json",
        },
        "axis_geometry_by_video": axis_info_by_video,
        "stats": stats,
    }
    (outdir / "wall_echo_axis_surface_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(summary.round(3).to_string(index=False))
    print(f"q-track rows: {len(tracks_df)}; consensus frames: {len(cons_df) if not cons_df.empty else 0}; "
          f"requested {stats['frames_requested']}, decoded {stats['frames_decoded']}, "
          f"missing {stats['cluster_frames_missing']}")
    print(f"wrote {outdir / 'wall_echo_axis_surface_comparison.csv'}")


if __name__ == "__main__":
    main()
