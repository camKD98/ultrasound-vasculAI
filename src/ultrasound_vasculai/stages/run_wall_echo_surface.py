#!/usr/bin/env python3
"""Anchor-released, brightness-aware, spatially contiguous spatiotemporal
wall-echo surface tracker (approximate heuristic, NOT exact joint 3D inference).

Fixes relative to run_wall_echo_spacetime.py / run_wall_echo_ridge.py:

  1. Candidate scoring no longer pulls every frame toward the fixed user
     endpoints: the old -1.3*midpoint_error term and +0.25 bracket bonus are
     replaced by --anchor-weight (default 0.2) and --bracket-bonus (default 0).
  2. Candidate pairs are rewarded for brightness: mean intensity at the two
     candidate peaks divided by a robust per-frame ROI brightness reference
     (p95 of all sampled profile intensities across q), clipped to [0, 1],
     multiplied by --brightness-weight. True vessel walls are usually among
     the brightest ROI structures; lumen darkness is NOT used as a hard
     constraint (flow/bubbles can make the lumen bright).
  3. A hierarchical spatial-temporal optimisation enforces along-vessel
     contiguity: a spatial Viterbi DP across q runs independently per frame
     (continuous near/far midpoint ridges, slowly varying width/separations),
     and a temporal Viterbi DP across frames runs independently per q (as in
     run_wall_echo_spacetime.py). The two are coupled ITERATIVELY: after a
     spatial pass, temporal emissions add coupling_weight * squared deviation
     of each candidate's near/far midpoints from the spatially selected
     positions; after a temporal pass, spatial emissions add the analogous
     coupling to the temporal solution. This is iterated conditional /
     heuristic coupling (a block-coordinate-descent-flavoured approximation),
     NOT exact joint inference over the full (q, t, state) lattice.
  4. Per-frame width aggregation uses confidence-weighted statistics instead
     of an unweighted median that lets a wrong q-majority outvote a correct
     but localised wall segment: surface_weighted_width_px (confidence-
     weighted median across q) and surface_best_segment_width_px (best
     sliding local-q segment by total confidence) are reported alongside
     surface_center_width_px (q nearest zero) and surface_median_width_px
     (unweighted non-fallback median, diagnostic).

Width is far_mid - near_mid in pixels along each transect; there is no mm
calibration. Spatial continuity is regularisation, not a hard constraint, and
physiological width change is only weakly penalised.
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

# Representative clusters for wall_echo_surface_qtime_examples.png:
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
    p.add_argument("--output-dir", default="modern_prototype/results/wall_echo_surface")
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


def frame_q_candidates(gray, cfg, q_values, qv, args):
    """Two-phase per-frame candidate enumeration.

    Phase 1 samples every q transect profile. Phase 2 computes the robust ROI
    brightness reference (p95 of all sampled intensities pooled over q) and
    enumerates near/far candidates per q with the modified scoring rule.
    Profile failures degrade to single fallback walls.

    Returns list over q of (near_list, far_list).
    """
    radius = float(cfg.get("search_radius_px", 9.0))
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
    for ts, intensity, length in profiles:
        try:
            near = enumerate_candidates_surface(
                ts, intensity, 0.0, radius, min_sep, max_sep, max_c,
                args.anchor_weight, args.bracket_bonus, args.brightness_weight, roi_ref)
            far = enumerate_candidates_surface(
                ts, intensity, length, radius, min_sep, max_sep, max_c,
                args.anchor_weight, args.bracket_bonus, args.brightness_weight, roi_ref)
        except Exception:
            near = fallback_wall(0.0, min_sep, max_sep)
            far = fallback_wall(length0, min_sep, max_sep)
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
    fig.savefig(outdir / "wall_echo_surface_qtime_examples.png", dpi=160)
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

    all_q_rows = []
    all_cons_rows = []
    example_store = {}
    for video, vrows in manifest.groupby("video", sort=False):
        if video not in configs or video not in crops:
            stats["skipped_no_config"].append(video)
            print(f"WARNING: missing setup/crop config for {video}; skipping")
            continue
        cfg = configs[video]
        x1, y1, x2, y2 = (float(cfg[k]) for k in ("x1", "y1", "x2", "y2"))
        dx, dy = x2 - x1, y2 - y1
        L = float(np.hypot(dx, dy))
        ux, uy = dx / L, dy / L
        qv = (-uy, ux)  # perpendicular; q symmetric so sign is arbitrary
        q_rows, cons_rows = process_video(video, vrows, cfg, crops[video], args,
                                          q_values, qv, stats, example_store)
        all_q_rows.extend(q_rows)
        all_cons_rows.extend(cons_rows)
        stats["clusters_processed"] += int(vrows.cluster_id.nunique())
        print(f"{video}: {len(q_rows)} q-rows, {len(cons_rows)} consensus frames over "
              f"{vrows.cluster_id.nunique()} clusters")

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
    tracks_path = outdir / "wall_echo_surface_qtime_tracks.csv.gz"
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
        rows.append(row)
    df = pd.DataFrame(rows)
    for prefix, col, _w, _s in WIDTH_DEFS:
        df[f"{prefix}_pct_dev"] = df.groupby("video")[col].transform(pct_dev)
    manual = load_manual(Path(__file__).resolve().parents[1])
    paired = df.merge(manual, on=["video", "condition", "slice_1based"], how="left", validate="many_to_one")
    for prefix, _col, _w, _s in WIDTH_DEFS:
        paired[f"{prefix}_pct_dev_error_pp"] = paired[f"{prefix}_pct_dev"] - paired.manual_pct_dev
    paired.to_csv(outdir / "wall_echo_surface_comparison.csv", index=False)

    summary = pd.DataFrame([summary_rows_for("all", paired)]
                           + [summary_rows_for(v, g) for v, g in paired.groupby("video")])
    summary.to_csv(outdir / "wall_echo_surface_summary.csv", index=False)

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
    fig.savefig(outdir / "fig_wall_echo_surface_relative_change.png", dpi=180)
    plt.close(fig)

    write_qtime_examples(outdir, example_store)

    metadata = {
        "arguments": vars(args),
        "method": {
            "approximation": "hierarchical heuristic with ITERATED CONDITIONAL coupling: alternating temporal Viterbi per q transect and spatial Viterbi per frame across q. NOT exact joint spatiotemporal inference; coupling is block-coordinate-descent-flavoured regularisation toward the other pass's midpoints.",
            "geometry": "u = P1->P2 across vessel; v = perpendicular (approx along-vessel); transects shifted by q*v, q in [-half, half] step roi_step_px",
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
        "tracks_file": "wall_echo_surface_qtime_tracks.csv.gz",
        "stats": stats,
    }
    (outdir / "wall_echo_surface_run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print(summary.round(3).to_string(index=False))
    print(f"q-track rows: {len(tracks_df)}; consensus frames: {len(cons_df) if not cons_df.empty else 0}; "
          f"requested {stats['frames_requested']}, decoded {stats['frames_decoded']}, "
          f"missing {stats['cluster_frames_missing']}")
    print(f"wrote {outdir / 'wall_echo_surface_comparison.csv'}")


if __name__ == "__main__":
    main()
