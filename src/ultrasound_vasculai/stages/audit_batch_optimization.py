#!/usr/bin/env python3
"""Batch optimization audit / visual-review triage for wall-echo pulse outputs.

This script is deliberately a *triage* tool, not a classifier of truth.  It
reads the full-video pulse rows, cycle-level QC table, pump protocol JSON and
axis-guide JSON, then writes transparent per-video metrics, review cases,
diagnostic figures, an overview heatmap, metadata and a short report.

Widths are pixel units.  Percent changes are within-video and are NOT mm
calibrated.  Sustained width steps are review triggers only: drug, probe,
protocol or branch changes can be physiological.
"""

import argparse
import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ROWS = (REPO_ROOT / "results" / "batch_wall_echo" / "pulse_analysis"
                / "wall_echo_axis_fullvideo_pulse_rows.csv.gz")
DEFAULT_CYCLES = (REPO_ROOT / "results" / "batch_wall_echo" / "pulse_analysis"
                  / "cycle_qc"
                  / "wall_echo_axis_fullvideo_pulse_cycles_qc.csv")
DEFAULT_PROTOCOL = REPO_ROOT / "batch_scaling" / "pump_protocol_batch_spectral.json"
DEFAULT_AXIS_GUIDES = (REPO_ROOT / "results" / "batch_wall_echo" / "axis_guides"
                       / "wall_echo_axis_guides.json")
DEFAULT_BATCH_VALIDATION = REPO_ROOT / "batch_scaling" / "batch_validation.csv"
DEFAULT_DILATION_INDEX = (REPO_ROOT / "results" / "batch_wall_echo"
                          / "dilation_timeseries"
                          / "batch_dilation_timeseries_index.csv")
DEFAULT_OUT = (REPO_ROOT / "results" / "batch_wall_echo" / "optimization_audit")

# ---------------------------------------------------------------------------
# Audit constants (mirrored in optimization_audit_metadata.json)
# ---------------------------------------------------------------------------
REF_WINDOW_S = 30.0
REF_FALLBACK_FRAC = 0.20
REF_MIN_ROWS = 10

STEP_HALF_WINDOW_S = 12.0       # each side of the central gap
STEP_GAP_S = 2.0                # central excluded gap
STEP_GRID_S = 1.0               # candidate centre spacing
STEP_MIN_SAMPLES = 20           # minimum fit-valid baseline rows per side
STEP_MIN_SPAN_S = 8.0           # minimum time span covered per side
STEP_CASE_MAX = 3               # maximum sustained-step cases per video
STEP_CASE_SEPARATION_S = 45.0
STEP_DETREND_S = 5.0            # rolling-median scale for baseline noise

LOW_EVIDENCE_THRESHOLD = 0.5
LOW_EVIDENCE_BIN_S = 5.0
LOW_EVIDENCE_BIN_MIN_ROWS = 3
LOW_EVIDENCE_BIN_FRAC = 0.5
LOW_EVIDENCE_MERGE_GAP_BINS = 1
LOW_EVIDENCE_CASE_MIN_S = 10.0
LOW_EVIDENCE_BURDEN_FRAC = 0.20

MOTION_CLUSTER_GAP_S = 5.0
MOTION_CLUSTER_MIN_N = 3
MOTION_CLUSTER_CASE_MAX = 3
MOTION_MAX_CLUSTER_CASES_PER_VIDEO = MOTION_CLUSTER_CASE_MAX

PROTOCOL_NEAR_TRANSITION_S = 15.0

AXIS_QUALITY_LOW = 0.45
AXIS_QUALITY_MEDIUM = 0.60
AXIS_MIN_QUALITY_LOW = 0.25

TIER_ORDER = {"high": 0, "medium": 1, "low": 2}
SCORE_COMPONENTS = [
    "score_sustained_step",
    "score_motion_artifacts",
    "score_low_evidence",
    "score_pulse_snr",
    "score_protocol_uncertainty",
    "score_axis_guide",
    "score_cycle_qc_coverage",
    "score_waveform_model_caution",
]
SCORE_COMPONENT_DOCS = {
    "score_sustained_step": "Largest positive plus largest negative sustained baseline step; 4/3/2/1 points each, summed and capped at 8.",
    "score_motion_artifacts": "Motion-supported width-spike burden and clustering; 0-4 points.",
    "score_low_evidence": "Low direct evidence and fallback burden, including longest 5-s-bin low-evidence regime; 0-4 points.",
    "score_pulse_snr": "Cycle pulse SNR / low-SNR fraction and amplitude-tier coverage; 0-4 points.",
    "score_protocol_uncertainty": "Specific protocol uncertainty only: low spectral confidence, fill/replace actions, or copied/review-required step timing; unconfirmed status alone scores 0.",
    "score_axis_guide": "Axis-guide selected quality, reliability and slope consistency; 0-4 points.",
    "score_cycle_qc_coverage": "Systolic-width QC good/review/low_confidence coverage; 0-3 points.",
    "score_waveform_model_caution": "Large low-rpm asymmetric/collapse-like waveform model/physiology caution; 0-1 point.",
}
MEASUREMENT_SCORE_COMPONENTS = [
    "score_sustained_step",
    "score_motion_artifacts",
    "score_low_evidence",
    "score_axis_guide",
    "score_cycle_qc_coverage",
]
MODEL_PROTOCOL_SCORE_COMPONENTS = [
    "score_pulse_snr",
    "score_protocol_uncertainty",
    "score_waveform_model_caution",
]
SCORE_COMPONENT_MAX_POINTS = {
    "score_sustained_step": 8,
    "score_motion_artifacts": 4,
    "score_low_evidence": 4,
    "score_pulse_snr": 4,
    "score_protocol_uncertainty": 4,
    "score_axis_guide": 4,
    "score_cycle_qc_coverage": 3,
    "score_waveform_model_caution": 1,
}
FOCUS_LABELS = [
    "tracking/branch review",
    "artifact/evidence optimization",
    "waveform endpoint model",
    "protocol review",
]
FOCUS_COMPONENTS = {
    "tracking/branch review": [
        "score_sustained_step",
        "score_axis_guide",
        "score_cycle_qc_coverage",
    ],
    "artifact/evidence optimization": [
        "score_motion_artifacts",
        "score_low_evidence",
    ],
    "waveform endpoint model": [
        "score_pulse_snr",
        "score_waveform_model_caution",
    ],
    "protocol review": ["score_protocol_uncertainty"],
}

DPI = 130


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def fnum(series_or_value, default=np.nan):
    """Coerce to float array/scalar, preserving NaN for missing values."""
    if isinstance(series_or_value, pd.Series):
        return pd.to_numeric(series_or_value, errors="coerce").to_numpy(float)
    try:
        return float(series_or_value)
    except (TypeError, ValueError):
        return float(default)


def bool_array(series, default=False):
    if series is None:
        return np.zeros(0, dtype=bool)
    if isinstance(series, pd.Series):
        s = series
    else:
        s = pd.Series(series)
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool).to_numpy()
    return s.fillna(default).astype(bool).to_numpy()


def finite_median(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def frac_true(mask, n=None):
    mask = np.asarray(mask, dtype=bool)
    if n is None:
        n = len(mask)
    return float(mask.sum() / n) if n else np.nan


def fmt(x, digits=3):
    if x is None or not np.isfinite(x):
        return ""
    return f"{float(x):.{digits}g}"


def safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


# ---------------------------------------------------------------------------
# Reference width (same definition as plot_batch_dilation_timeseries.py)
# ---------------------------------------------------------------------------
def reference_width(rows):
    t = rows["seconds"].to_numpy(float)
    base = rows["pulse_baseline_width_px"].to_numpy(float)
    fit_ok = bool_array(rows.get("pulse_fit_valid"), False)
    valid = np.isfinite(t) & np.isfinite(base) & fit_ok
    duration = float(np.nanmax(t)) if len(t) else 0.0

    end_primary = min(REF_WINDOW_S, duration)
    m = valid & (t < end_primary)
    if m.sum() >= REF_MIN_ROWS:
        return {"ref_width_px": float(np.median(base[m])),
                "ref_window_s": float(end_primary),
                "ref_window_label": f"first {end_primary:.1f} s"}

    end_fb = max(REF_FALLBACK_FRAC * duration, end_primary)
    m2 = valid & (t < end_fb)
    if m2.sum() >= REF_MIN_ROWS:
        return {"ref_width_px": float(np.median(base[m2])),
                "ref_window_s": float(end_fb),
                "ref_window_label": f"first {REF_FALLBACK_FRAC:.0%} of video "
                                    f"({end_fb:.1f} s)"}

    if valid.sum():
        return {"ref_width_px": float(np.nanmedian(base[valid])),
                "ref_window_s": float(duration),
                "ref_window_label": "all valid rows (insufficient early data)"}
    return {"ref_width_px": np.nan, "ref_window_s": np.nan,
            "ref_window_label": "no valid baseline rows"}


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------
def protocol_transitions(proto_entry):
    """Times where consecutive protocol segments change rpm."""
    segs = (proto_entry or {}).get("segments") or []
    transitions = []
    prev_rpm = None
    for seg in segs:
        try:
            rpm = float(seg.get("rpm"))
            t0 = float(seg.get("t_start_s"))
        except (TypeError, ValueError):
            continue
        if prev_rpm is not None and np.isfinite(rpm) and np.isfinite(prev_rpm) \
                and abs(rpm - prev_rpm) > 1e-9:
            transitions.append(t0)
        prev_rpm = rpm
    return sorted(set(transitions))


def nearest_transition(t, transitions):
    if not transitions or not np.isfinite(t):
        return np.nan, np.nan
    tr = np.asarray(transitions, dtype=float)
    i = int(np.argmin(np.abs(tr - t)))
    d = float(t - tr[i])
    return float(d), float(abs(d))


def protocol_summary_fields(proto_entry):
    pe = proto_entry or {}
    segs = pe.get("segments") or []
    rpms = []
    for s in segs:
        try:
            rpms.append(float(s.get("rpm")))
        except (TypeError, ValueError):
            pass
    rpms = np.asarray(rpms, dtype=float)
    rpms = rpms[np.isfinite(rpms)]
    ssi = pe.get("spectral_step_inference") or {}
    return {
        "protocol_type": pe.get("protocol_type", ""),
        "protocol_confidence": pe.get("spectral_confidence", ""),
        "protocol_action": pe.get("spectral_action", ""),
        "protocol_review_status": pe.get("review_status", ""),
        "protocol_user_confirmed": bool(pe.get("user_confirmed", False)),
        "protocol_source": pe.get("protocol_source", ""),
        "protocol_n_segments": int(len(segs)),
        "protocol_rpm_min": float(np.min(rpms)) if len(rpms) else np.nan,
        "protocol_rpm_max": float(np.max(rpms)) if len(rpms) else np.nan,
        "protocol_spectral_best_mean_coherence":
            fnum(pe.get("spectral_best_mean_coherence")),
        "protocol_spectral_best_window_fraction":
            fnum(pe.get("spectral_best_window_fraction")),
        "protocol_spectral_inferred_rpm": fnum(pe.get("spectral_inferred_rpm")),
        "protocol_analysis_start_s": fnum(pe.get("analysis_start_s")),
        "protocol_analysis_end_s": fnum(pe.get("analysis_end_s")),
        "protocol_evidence": str(pe.get("evidence", "")),
        "protocol_spectral_review_note": str(pe.get("spectral_review_note", "")),
        "protocol_spectral_step_mean_coherence": fnum(ssi.get("mean_coherence")),
        "protocol_spectral_step_copied_mean_coherence": fnum(ssi.get("copied_mean_coherence")),
        "protocol_spectral_step_improvement_over_copied": fnum(ssi.get("improvement_over_copied")),
        "protocol_spectral_step_transition_times_s": ",".join(
            f"{fnum(x):g}" for x in (ssi.get("transition_times_s") or [])),
    }


# ---------------------------------------------------------------------------
# Axis-guide helpers
# ---------------------------------------------------------------------------
def axis_guide_fields(axis_payload, video):
    videos = (axis_payload or {}).get("videos", {})
    entry = videos.get(video) or {}
    selected = entry.get("selected") or {}
    near = entry.get("near") or {}
    far = entry.get("far") or {}
    qualities = []
    for wall in (near, far):
        q = fnum(wall.get("guide_quality"))
        if np.isfinite(q):
            qualities.append(q)
    min_q = float(np.min(qualities)) if qualities else np.nan
    return {
        "axis_guide_selected_wall": selected.get("selected_wall", ""),
        "axis_guide_selected_quality": fnum(selected.get("selected_quality",
                                                          selected.get("guide_quality"))),
        "axis_guide_min_wall_quality": min_q,
        "axis_guide_reliable": bool(selected.get("guide_reliable", False)),
        "axis_guide_slopes_consistent": bool(entry.get("slopes_consistent",
                                                       selected.get("slopes_consistent", False))),
        "axis_guide_selection_reason": selected.get("selection_reason", ""),
        "axis_guide_near_quality": fnum(near.get("guide_quality")),
        "axis_guide_far_quality": fnum(far.get("guide_quality")),
    }


# ---------------------------------------------------------------------------
# Cycle QC metrics
# ---------------------------------------------------------------------------
def tier_counts(cyc, col):
    if col not in cyc.columns or not len(cyc):
        return {"good": 0, "review": 0, "low_confidence": 0, "n": 0}
    vals = cyc[col].fillna("other").astype(str)
    n = int(len(vals))
    return {
        "good": int((vals == "good").sum()),
        "review": int((vals == "review").sum()),
        "low_confidence": int((vals == "low_confidence").sum()),
        "n": n,
    }


def cycle_metrics(cyc):
    out = {}
    n = int(len(cyc))
    out["n_cycles"] = n
    for prefix, col in [
        ("sys", "qc_systolic_width_use_tier"),
        ("dia", "qc_diastolic_width_use_tier"),
        ("amp", "qc_pulse_amplitude_use_tier"),
    ]:
        tc = tier_counts(cyc, col)
        for k in ("good", "review", "low_confidence"):
            out[f"frac_cycles_{prefix}_tier_{k}"] = \
                float(tc[k] / tc["n"]) if tc["n"] else np.nan
        out[f"n_cycles_{prefix}_tier_good"] = tc["good"]
        out[f"n_cycles_{prefix}_tier_review"] = tc["review"]
        out[f"n_cycles_{prefix}_tier_low"] = tc["low_confidence"]

    for col, name in [
        ("resid_mad_px", "median_cycle_resid_mad_px"),
        ("qc_pulse_snr", "median_cycle_pulse_snr"),
        ("pulse_amplitude_px", "median_cycle_pulse_amplitude_px"),
        ("qc_cycle_frac_zero_evidence", "median_cycle_frac_zero_evidence"),
        ("qc_cycle_frac_motion_spike", "median_cycle_frac_motion_spike"),
        ("pulse_input_fraction", "median_cycle_pulse_input_fraction"),
        ("fit_row_coverage", "median_cycle_fit_row_coverage"),
    ]:
        out[name] = finite_median(cyc[col].to_numpy(float)) if col in cyc.columns and n else np.nan

    for col, name in [
        ("qc_low_snr", "frac_cycles_low_snr"),
        ("qc_artifact_contaminated", "frac_cycles_artifact_contaminated"),
        ("qc_low_fit_coverage", "frac_cycles_low_fit_coverage"),
        ("qc_edge_or_partial", "frac_cycles_edge_or_partial"),
        ("partial_cycle", "frac_cycles_partial"),
        ("bad_cycle", "frac_cycles_bad"),
    ]:
        if col in cyc.columns and n:
            out[name] = frac_true(bool_array(cyc[col], False), n)
        else:
            out[name] = np.nan

    # Waveform/model-caution metrics (within-cycle baseline normalization).
    base = cyc["qc_cycle_baseline_px"].to_numpy(float) if "qc_cycle_baseline_px" in cyc.columns else np.full(n, np.nan)
    amp = cyc["pulse_amplitude_px"].to_numpy(float) if "pulse_amplitude_px" in cyc.columns else np.full(n, np.nan)
    dia = cyc["width_diastolic_px"].to_numpy(float) if "width_diastolic_px" in cyc.columns else np.full(n, np.nan)
    sysw = cyc["width_systolic_px"].to_numpy(float) if "width_systolic_px" in cyc.columns else np.full(n, np.nan)
    rpm = cyc["rpm_mean"].to_numpy(float) if "rpm_mean" in cyc.columns else np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp_pct = amp / base * 100.0
        dia_drop = (base - dia) / base * 100.0
        sys_rise = (sysw - base) / base * 100.0
    out["cycle_amp_pct_baseline_median"] = finite_median(amp_pct)
    out["cycle_amp_pct_baseline_p95"] = float(np.nanpercentile(amp_pct, 95)) if np.isfinite(amp_pct).any() else np.nan
    out["cycle_amp_pct_baseline_max"] = float(np.nanmax(amp_pct)) if np.isfinite(amp_pct).any() else np.nan
    out["cycle_diastolic_drop_pct_baseline_median"] = finite_median(dia_drop)
    out["cycle_diastolic_drop_pct_baseline_p95"] = float(np.nanpercentile(dia_drop, 95)) if np.isfinite(dia_drop).any() else np.nan
    out["cycle_systolic_rise_pct_baseline_p95"] = float(np.nanpercentile(sys_rise, 95)) if np.isfinite(sys_rise).any() else np.nan
    out["cycle_rpm_mean_median"] = finite_median(rpm)
    out["cycle_rpm_mean_min"] = float(np.nanmin(rpm)) if np.isfinite(rpm).any() else np.nan
    out["cycle_rpm_mean_max"] = float(np.nanmax(rpm)) if np.isfinite(rpm).any() else np.nan
    return out


# ---------------------------------------------------------------------------
# Row-level interval / motion metrics
# ---------------------------------------------------------------------------
def low_evidence_mask(rows):
    ev = rows["evidence_fraction"].to_numpy(float) if "evidence_fraction" in rows.columns else np.full(len(rows), np.nan)
    nf = rows["n_q_nonfallback"].to_numpy(float) if "n_q_nonfallback" in rows.columns else np.full(len(rows), np.nan)
    return (~np.isfinite(ev)) | (ev < LOW_EVIDENCE_THRESHOLD) | (nf <= 0)


def low_evidence_intervals(t, low_mask):
    """5-s-bin low-evidence regimes; bins are 'low' when >=50% of rows are low.

    Adjacent marked bins are merged allowing one unmarked bin.  This measures
    sustained low-evidence regimes rather than every fragmented row.
    """
    t = np.asarray(t, dtype=float)
    low_mask = np.asarray(low_mask, dtype=bool)
    out = {
        "low_evidence_interval_start_s": np.nan,
        "low_evidence_interval_end_s": np.nan,
        "low_evidence_interval_duration_s": np.nan,
        "low_evidence_interval_mean_bin_frac": np.nan,
        "n_low_evidence_bins": 0,
        "frac_5s_bins_low_evidence": np.nan,
    }
    if len(t) == 0 or not np.isfinite(t).any():
        return out
    tmin = float(np.nanmin(t))
    tmax = float(np.nanmax(t))
    edges = np.arange(np.floor(tmin / LOW_EVIDENCE_BIN_S) * LOW_EVIDENCE_BIN_S,
                      np.ceil(tmax / LOW_EVIDENCE_BIN_S) * LOW_EVIDENCE_BIN_S + LOW_EVIDENCE_BIN_S + 1e-9,
                      LOW_EVIDENCE_BIN_S)
    marked = []
    bin_fracs = []
    for i in range(len(edges) - 1):
        m = (t >= edges[i]) & (t < edges[i + 1])
        n = int(m.sum())
        if n >= LOW_EVIDENCE_BIN_MIN_ROWS:
            fr = float(low_mask[m].mean())
            bin_fracs.append(fr)
            if fr >= LOW_EVIDENCE_BIN_FRAC:
                marked.append(i)
    if not marked:
        out["frac_5s_bins_low_evidence"] = 0.0 if bin_fracs else np.nan
        return out

    groups = []
    s = marked[0]
    last = marked[0]
    for i in marked[1:]:
        if i - last <= LOW_EVIDENCE_MERGE_GAP_BINS + 1:
            last = i
        else:
            groups.append((s, last))
            s = last = i
    groups.append((s, last))

    best = None
    for a, b in groups:
        start = float(edges[a])
        end = float(edges[b + 1])
        frs = [bin_fracs[j] for j in range(a, b + 1) if j < len(bin_fracs)]
        # bin_fracs only contains bins with enough rows; index alignment is not
        # guaranteed, so recompute mean over marked bins directly.
        vals = []
        for j in range(a, b + 1):
            m = (t >= edges[j]) & (t < edges[j + 1])
            if m.sum() >= LOW_EVIDENCE_BIN_MIN_ROWS:
                vals.append(float(low_mask[m].mean()))
        mean_fr = float(np.mean(vals)) if vals else np.nan
        rec = {"start": start, "end": end, "duration": end - start,
               "mean_frac": mean_fr, "n_bins": b - a + 1}
        if best is None or (rec["duration"], rec["mean_frac"] if np.isfinite(rec["mean_frac"]) else -1) > \
                (best["duration"], best["mean_frac"] if np.isfinite(best["mean_frac"]) else -1):
            best = rec
    out.update({
        "low_evidence_interval_start_s": best["start"],
        "low_evidence_interval_end_s": best["end"],
        "low_evidence_interval_duration_s": best["duration"],
        "low_evidence_interval_mean_bin_frac": best["mean_frac"],
        "n_low_evidence_bins": int(sum(b - a + 1 for a, b in groups)),
        "frac_5s_bins_low_evidence": float(len(marked) / max(len(bin_fracs), 1)),
    })
    return out


def motion_metrics(t, spike_mask):
    t = np.asarray(t, dtype=float)
    spike_mask = np.asarray(spike_mask, dtype=bool)
    st = np.sort(t[spike_mask & np.isfinite(t)])
    out = {
        "n_motion_spikes": int(len(st)),
        "frac_rows_motion_spike": frac_true(spike_mask, len(t)),
        "max_motion_spikes_rolling_60s": 0,
        "max_motion_spike_window_start_s": np.nan,
        "max_motion_spike_window_end_s": np.nan,
        "n_motion_spike_clusters_ge3": 0,
        "max_motion_spike_cluster_n": 0,
        "max_motion_spike_cluster_duration_s": np.nan,
    }
    if len(st) == 0:
        return out, []

    max_n = 0
    max_start = np.nan
    for i, x in enumerate(st):
        j = int(np.searchsorted(st, x + 60.0, side="right"))
        n = j - i
        if n > max_n:
            max_n = n
            max_start = float(x)
    out["max_motion_spikes_rolling_60s"] = int(max_n)
    if np.isfinite(max_start):
        out["max_motion_spike_window_start_s"] = max_start
        out["max_motion_spike_window_end_s"] = max_start + 60.0

    clusters = []
    s = st[0]
    last = st[0]
    members = [st[0]]
    for x in st[1:]:
        if x - last <= MOTION_CLUSTER_GAP_S:
            last = x
            members.append(x)
        else:
            clusters.append({"start": float(s), "end": float(last),
                             "n": len(members), "times": np.asarray(members)})
            s = last = x
            members = [x]
    clusters.append({"start": float(s), "end": float(last),
                     "n": len(members), "times": np.asarray(members)})
    for c in clusters:
        c["duration_s"] = c["end"] - c["start"]
    ge3 = [c for c in clusters if c["n"] >= MOTION_CLUSTER_MIN_N]
    out["n_motion_spike_clusters_ge3"] = int(len(ge3))
    if ge3:
        big = max(ge3, key=lambda c: (c["n"], c["duration_s"]))
        out["max_motion_spike_cluster_n"] = int(big["n"])
        out["max_motion_spike_cluster_duration_s"] = float(big["duration_s"])
    return out, clusters


# ---------------------------------------------------------------------------
# Sustained-step detection on pulse_baseline_width_px
# ---------------------------------------------------------------------------
def baseline_noise_scale(t, y, cycle_resid_mad):
    """Robust noise scale for baseline step ratios.

    Uses the larger of (a) MAD of baseline after removing a ~5 s rolling median
    and (b) the median cycle ``resid_mad_px`` (already a robust sigma).  The
    maximum is deliberately conservative: the fitted baseline can be smoother
    than the raw measurement noise that the cycle residuals capture.
    """
    candidates = []
    finite = np.isfinite(y)
    if finite.sum() >= 30:
        tt = t[finite]
        yy = y[finite]
        dt = float(np.median(np.diff(tt))) if len(tt) > 1 else np.nan
        if np.isfinite(dt) and dt > 0:
            win = int(round(STEP_DETREND_S / dt))
            win = max(11, win + (1 - win % 2))  # odd window
            med = pd.Series(yy).rolling(win, center=True,
                                        min_periods=max(11, win // 3)).median().to_numpy()
            det = yy - med
            det = det[np.isfinite(det)]
            if len(det) >= 20:
                mad = float(1.4826 * np.median(np.abs(det - np.median(det))))
                if np.isfinite(mad) and mad > 0:
                    candidates.append(mad)
    rm = fnum(cycle_resid_mad)
    if np.isfinite(rm) and rm > 0:
        candidates.append(float(rm))
    return max(candidates) if candidates else np.nan


def sustained_step_candidates(t, y, ref_w, noise_scale, transitions):
    """Scan 1-s-spaced candidate centres for sustained baseline shifts.

    For centre tc, compare medians in [tc-13s, tc-1s] and [tc+1s, tc+13s]
    (12 s windows around a 2 s central gap).  Returns a list of dicts.
    """
    order = np.argsort(t)
    t = np.asarray(t, dtype=float)[order]
    y = np.asarray(y, dtype=float)[order]
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 2 * STEP_MIN_SAMPLES:
        return []
    half = STEP_HALF_WINDOW_S
    gap_half = STEP_GAP_S / 2.0
    start = t[0] + half + gap_half
    end = t[-1] - half - gap_half
    if end <= start:
        return []

    out = []
    noise = float(noise_scale) if np.isfinite(noise_scale) and noise_scale > 0 else np.nan
    for tc in np.arange(start, end + 1e-9, STEP_GRID_S):
        a0 = int(np.searchsorted(t, tc - gap_half - half, side="left"))
        a1 = int(np.searchsorted(t, tc - gap_half, side="right"))
        b0 = int(np.searchsorted(t, tc + gap_half, side="left"))
        b1 = int(np.searchsorted(t, tc + gap_half + half, side="right"))
        n_pre, n_post = a1 - a0, b1 - b0
        if n_pre < STEP_MIN_SAMPLES or n_post < STEP_MIN_SAMPLES:
            continue
        if t[a1 - 1] - t[a0] < STEP_MIN_SPAN_S or t[b1 - 1] - t[b0] < STEP_MIN_SPAN_S:
            continue
        pre = y[a0:a1]
        post = y[b0:b1]
        pre_med = float(np.median(pre))
        post_med = float(np.median(post))
        delta = post_med - pre_med
        pct_pre = delta / pre_med * 100.0 if np.isfinite(pre_med) and pre_med != 0 else np.nan
        pct_ref = delta / ref_w * 100.0 if np.isfinite(ref_w) and ref_w != 0 else np.nan
        ratio = abs(delta) / noise if np.isfinite(noise) and noise > 0 else np.nan
        d_trans, d_abs = nearest_transition(tc, transitions)
        out.append({
            "t_s": float(tc),
            "pre_median_px": pre_med,
            "post_median_px": post_med,
            "delta_px": float(delta),
            "delta_pct_pre": float(pct_pre) if np.isfinite(pct_pre) else np.nan,
            "delta_pct_ref": float(pct_ref) if np.isfinite(pct_ref) else np.nan,
            "abs_delta_pct_effective": float(max(abs(pct_pre) if np.isfinite(pct_pre) else -np.inf,
                                                 abs(pct_ref) if np.isfinite(pct_ref) else -np.inf)),
            "noise_ratio": float(ratio) if np.isfinite(ratio) else np.nan,
            "n_pre": int(n_pre),
            "n_post": int(n_post),
            "distance_to_protocol_transition_s": d_trans,
            "abs_distance_to_protocol_transition_s": d_abs,
            "near_protocol_transition": bool(np.isfinite(d_abs) and d_abs <= PROTOCOL_NEAR_TRANSITION_S),
        })
    return out


def step_significant(rec):
    ap = rec.get("abs_delta_pct_effective", np.nan)
    ratio = rec.get("noise_ratio", np.nan)
    ratio_ok = np.isfinite(ratio)
    if not np.isfinite(ap):
        return False
    if ap >= 5.0:
        return True
    if ap >= 2.5 and ratio_ok and ratio >= 3.0:
        return True
    if rec.get("abs_delta_pct_ref", np.nan) >= 5.0 and ratio_ok and ratio >= 2.0:
        return True
    return False


def select_step_cases(candidates):
    """Select up to STEP_CASE_MAX clearly separated sustained-step cases.

    Always prefers the largest positive and largest negative significant
    candidates, then fills remaining slots by absolute percent change.
    """
    sig = [r for r in candidates if step_significant(r)]
    if not sig:
        return []
    chosen = []
    pos = [r for r in sig if r["delta_px"] > 0]
    neg = [r for r in sig if r["delta_px"] < 0]
    if pos:
        chosen.append(max(pos, key=lambda r: r["delta_px"]))
    if neg:
        chosen.append(min(neg, key=lambda r: r["delta_px"]))
    # De-duplicate by time (pos/neg cannot normally coincide, but be safe).
    uniq = []
    for r in chosen:
        if all(abs(r["t_s"] - u["t_s"]) > 1e-6 for u in uniq):
            uniq.append(r)
    chosen = uniq

    extras = sorted(sig, key=lambda r: r["abs_delta_pct_effective"], reverse=True)
    for r in extras:
        if len(chosen) >= STEP_CASE_MAX:
            break
        if any(abs(r["t_s"] - c["t_s"]) < 1e-6 for c in chosen):
            continue
        if all(abs(r["t_s"] - c["t_s"]) >= STEP_CASE_SEPARATION_S for c in chosen):
            chosen.append(r)
    return sorted(chosen, key=lambda r: r["t_s"])


def largest_steps(candidates, sign):
    if not candidates:
        return None
    vals = [r for r in candidates if (r["delta_px"] > 0 if sign == "pos" else r["delta_px"] < 0)]
    if not vals:
        return None
    return max(vals, key=lambda r: r["delta_px"]) if sign == "pos" else \
        min(vals, key=lambda r: r["delta_px"])


def step_points(rec):
    if rec is None:
        return 0
    ap = rec.get("abs_delta_pct_effective", np.nan)
    ratio = rec.get("noise_ratio", np.nan)
    ratio = ratio if np.isfinite(ratio) else 0.0
    if not np.isfinite(ap):
        return 0
    if ap >= 10.0 and ratio >= 3.0:
        return 4
    if ap >= 5.0 and ratio >= 2.0:
        return 3
    if ap >= 3.0 and ratio >= 3.0:
        return 2
    if ap >= 2.0 and ratio >= 5.0:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Scoring (explicit additive points; see metadata JSON)
# ---------------------------------------------------------------------------
def score_motion(mot):
    n = mot.get("n_motion_spikes", 0)
    frac = mot.get("frac_rows_motion_spike", np.nan)
    max60 = mot.get("max_motion_spikes_rolling_60s", 0)
    ncl = mot.get("n_motion_spike_clusters_ge3", 0)
    frac = frac if np.isfinite(frac) else 0.0
    if frac >= 0.010 or max60 >= 30:
        return 4
    if frac >= 0.005 or max60 >= 15 or ncl >= 8:
        return 3
    if frac >= 0.002 or max60 >= 8 or ncl >= 4:
        return 2
    if n >= 3 or max60 >= 3:
        return 1
    return 0


def score_low_evidence(m, ev_frac_lt_05, fallback_frac):
    longest = m.get("low_evidence_interval_duration_s", np.nan)
    longest = longest if np.isfinite(longest) else 0.0
    ev_frac = ev_frac_lt_05 if np.isfinite(ev_frac_lt_05) else 0.0
    fb = fallback_frac if np.isfinite(fallback_frac) else 0.0
    if ev_frac >= 0.40 or longest >= 60.0:
        return 4
    if ev_frac >= 0.20 or longest >= 30.0:
        return 3
    if ev_frac >= 0.10 or longest >= LOW_EVIDENCE_CASE_MIN_S or fb >= 0.20:
        return 2
    if ev_frac >= 0.03 or fb >= 0.10:
        return 1
    return 0


def score_pulse_snr(m):
    snr = m.get("median_cycle_pulse_snr", np.nan)
    low = m.get("frac_cycles_low_snr", np.nan)
    amp_good = m.get("frac_cycles_amp_tier_good", np.nan)
    low = low if np.isfinite(low) else 0.0
    snr_ok = np.isfinite(snr)
    if (snr_ok and snr < 2.0) or low >= 0.70:
        return 4
    if (snr_ok and snr < 3.0) or low >= 0.40:
        return 3
    if low >= 0.20 or (np.isfinite(amp_good) and amp_good < 0.80):
        return 2
    if low >= 0.10 or (np.isfinite(amp_good) and amp_good < 0.90):
        return 1
    return 0


def score_protocol(pf):
    """Score specific protocol uncertainty, not the mere absence of confirmation."""
    score = 0
    action = str(pf.get("protocol_action", ""))
    conf = str(pf.get("protocol_confidence", "")).lower()
    review = str(pf.get("protocol_review_status", ""))
    if conf == "low" or action in {"replace_existing_mismatch", "replace_step_timing",
                                   "fill_missing_with_inferred"}:
        score += 2
    if action == "retain_copied_step_timing" or "step_timing" in review:
        score += 1
    return min(4, score)


def score_axis(ax):
    selq = ax.get("axis_guide_selected_quality", np.nan)
    minq = ax.get("axis_guide_min_wall_quality", np.nan)
    reliable = ax.get("axis_guide_reliable", False)
    consistent = ax.get("axis_guide_slopes_consistent", False)
    score = 0
    if (not reliable) or (not consistent):
        score += 3
    if np.isfinite(selq):
        if selq < 0.30:
            score += 3
        elif selq < AXIS_QUALITY_LOW:
            score += 2
        elif selq < AXIS_QUALITY_MEDIUM:
            score += 1
    if np.isfinite(minq) and minq < AXIS_MIN_QUALITY_LOW and \
            (not np.isfinite(selq) or selq < AXIS_QUALITY_MEDIUM):
        score += 1
    return min(4, score)


def score_cycle_qc(m):
    good = m.get("frac_cycles_sys_tier_good", np.nan)
    low = m.get("frac_cycles_sys_tier_low_confidence", np.nan)
    review = m.get("frac_cycles_sys_tier_review", np.nan)
    non_good = (review if np.isfinite(review) else 0.0) + \
               (low if np.isfinite(low) else 0.0)
    good_v = good if np.isfinite(good) else 1.0
    if good_v < 0.70 or (np.isfinite(low) and low > 0.05):
        return 3
    if good_v < 0.80 or non_good > 0.25:
        return 2
    if good_v < 0.90 or non_good > 0.10:
        return 1
    return 0


def waveform_model_caution(m, pf):
    rpm_med = m.get("cycle_rpm_mean_median", np.nan)
    rpm_min = m.get("cycle_rpm_mean_min", np.nan)
    amp_p95 = m.get("cycle_amp_pct_baseline_p95", np.nan)
    dia_p95 = m.get("cycle_diastolic_drop_pct_baseline_p95", np.nan)
    # Low-rpm, large-amplitude, collapse-like asymmetry: physiological/model
    # caution, explicitly NOT an artifact label.
    return bool(np.isfinite(rpm_med) and rpm_med <= 7.5 and
                np.isfinite(amp_p95) and amp_p95 >= 25.0 and
                np.isfinite(dia_p95) and dia_p95 >= 15.0)


def low_amplitude_pulsatility(m):
    snr = m.get("median_cycle_pulse_snr", np.nan)
    amp_med = m.get("cycle_amp_pct_baseline_median", np.nan)
    return bool((np.isfinite(snr) and snr < 3.0) and
                (np.isfinite(amp_med) and amp_med < 2.0))


def grouped_priority_scores(scores):
    measurement = float(sum(scores.get(c, 0) for c in MEASUREMENT_SCORE_COMPONENTS))
    model_protocol = float(sum(scores.get(c, 0) for c in MODEL_PROTOCOL_SCORE_COMPONENTS))
    return measurement, model_protocol


def primary_optimization_focus(scores):
    """Map dominant component scores to concise review-focus labels.

    A focus is selected when its associated component-point sum is within one
    point of the largest focus sum (and at least 2 points), so close calls are
    semicolon-separated.  With no positive component score the video is routine.
    """
    points = {
        label: float(sum(scores.get(c, 0) for c in comps))
        for label, comps in FOCUS_COMPONENTS.items()
    }
    positive = {k: v for k, v in points.items() if v > 0}
    if not positive:
        return "routine validation"
    max_pts = max(positive.values())
    cutoff = max(2.0, max_pts - 1.0)
    selected = [label for label in FOCUS_LABELS if points[label] >= cutoff]
    if not selected:
        selected = [label for label in FOCUS_LABELS if points[label] == max_pts]
    return "; ".join(selected) if selected else "routine validation"


def audit_priority_tier(scores, measurement_score, model_protocol_score):
    """Tier primarily on measurement integrity; model/protocol can reach medium."""
    if (measurement_score >= 7.0 or
            scores.get("score_sustained_step", 0) >= 5 or
            scores.get("score_motion_artifacts", 0) >= 4):
        return "high"
    if measurement_score >= 4.0 or model_protocol_score >= 5.0:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Review-case construction
# ---------------------------------------------------------------------------
def add_case(cases, case_type, severity, video, time_s=np.nan,
             interval_start_s=np.nan, interval_end_s=np.nan,
             primary_metric="", primary_value=np.nan, primary_unit="",
             secondary_metric="", secondary_value=np.nan, secondary_unit="",
             threshold="", detail="", near_transition=False,
             distance_transition=np.nan, question="", action="",
             score_component=""):
    cases.append({
        "case_id": f"{video}|{case_type}|{fmt(time_s if np.isfinite(time_s) else interval_start_s, 3)}|{len(cases)}",
        "case_type": case_type,
        "severity": severity,
        "video": video,
        "time_s": float(time_s) if np.isfinite(time_s) else np.nan,
        "interval_start_s": float(interval_start_s) if np.isfinite(interval_start_s) else np.nan,
        "interval_end_s": float(interval_end_s) if np.isfinite(interval_end_s) else np.nan,
        "interval_duration_s": (float(interval_end_s - interval_start_s)
                                if np.isfinite(interval_start_s) and np.isfinite(interval_end_s) else np.nan),
        "near_protocol_transition": bool(near_transition),
        "distance_to_protocol_transition_s": float(distance_transition) if np.isfinite(distance_transition) else np.nan,
        "primary_metric": primary_metric,
        "primary_value": float(primary_value) if np.isfinite(primary_value) else np.nan,
        "primary_unit": primary_unit,
        "secondary_metric": secondary_metric,
        "secondary_value": float(secondary_value) if np.isfinite(secondary_value) else np.nan,
        "secondary_unit": secondary_unit,
        "threshold": threshold,
        "detail": detail,
        "recommended_visual_review_question": question,
        "suggested_next_action": action,
        "score_component": score_component,
    })


def step_case_severity(rec):
    ap = rec.get("abs_delta_pct_effective", np.nan)
    ratio = rec.get("noise_ratio", np.nan)
    ratio = ratio if np.isfinite(ratio) else 0.0
    if (np.isfinite(ap) and ap >= 15.0) or (np.isfinite(ap) and ap >= 10.0 and ratio >= 3.0):
        return "high"
    if np.isfinite(ap) and (ap >= 5.0 or (ap >= 3.0 and ratio >= 3.0)):
        return "medium"
    return "low"


def build_cases(video, ctx):
    cases = []
    m = ctx["metrics"]
    pf = ctx["protocol_fields"]
    ax = ctx["axis_fields"]

    # Sustained width steps.
    for rec in ctx["step_cases"]:
        sign = "increase" if rec["delta_px"] > 0 else "decrease"
        ap = rec.get("abs_delta_pct_effective", np.nan)
        ratio = rec.get("noise_ratio", np.nan)
        detail = (f"{sign} of {abs(rec['delta_px']):.3f} px "
                  f"({rec['delta_pct_pre']:+.2f}% pre-window, "
                  f"{rec['delta_pct_ref']:+.2f}% reference); "
                  f"pre/post medians {rec['pre_median_px']:.3f}/"
                  f"{rec['post_median_px']:.3f} px; noise ratio "
                  f"{fmt(ratio, 3)}; n={rec['n_pre']}/{rec['n_post']}.")
        if rec.get("near_protocol_transition"):
            detail += (f" Near protocol transition "
                       f"({fmt(rec['distance_to_protocol_transition_s'], 3)} s); "
                       "protocol-aligned change is annotated, not suppressed.")
        add_case(
            cases, "sustained_width_step", step_case_severity(rec), video,
            time_s=rec["t_s"],
            interval_start_s=rec["t_s"] - STEP_HALF_WINDOW_S - STEP_GAP_S / 2.0,
            interval_end_s=rec["t_s"] + STEP_HALF_WINDOW_S + STEP_GAP_S / 2.0,
            primary_metric="baseline_width_step_pct_pre",
            primary_value=rec["delta_pct_pre"], primary_unit="percent",
            secondary_metric="baseline_width_step_noise_ratio",
            secondary_value=rec["noise_ratio"], secondary_unit="ratio",
            threshold="review trigger: |pct|>=5% or |pct|>=2.5% with noise ratio>=3",
            detail=detail,
            near_transition=rec.get("near_protocol_transition", False),
            distance_transition=rec.get("distance_to_protocol_transition_s", np.nan),
            question="Does the baseline width show a genuine sustained regime shift here (drug/probe/protocol/branch), or is this branch switching/mistracking?",
            action="Visually inspect the raw echo, axis overlay and nearby protocol timing; mark the interval for re-track/exclusion if mistracking is confirmed, otherwise annotate as a real regime change.",
            score_component="score_sustained_step")

    # Motion artifact clusters (top few per video) plus a burden case when needed.
    clusters = [c for c in ctx["motion_clusters"]
                if c["n"] >= MOTION_CLUSTER_MIN_N and
                (c["duration_s"] >= 2.0 or c["n"] >= 5)]
    clusters = sorted(clusters, key=lambda c: (c["n"], c["duration_s"]), reverse=True)
    for c in clusters[:MOTION_CLUSTER_CASE_MAX]:
        mid = 0.5 * (c["start"] + c["end"])
        dtrans, dabs = nearest_transition(mid, ctx["transitions"])
        sev = "high" if c["n"] >= 10 or c["duration_s"] >= 10.0 else \
              "medium" if c["n"] >= 5 or c["duration_s"] >= 5.0 else "low"
        add_case(
            cases, "motion_artifact_cluster", sev, video,
            time_s=mid, interval_start_s=c["start"], interval_end_s=c["end"],
            primary_metric="n_motion_spikes_in_cluster", primary_value=c["n"], primary_unit="count",
            secondary_metric="cluster_duration_s", secondary_value=c["duration_s"], secondary_unit="s",
            threshold="cluster gap<=5 s; report clusters with n>=3 and duration>=2 s or n>=5",
            detail=(f"{c['n']} motion-supported width-spike rows clustered over "
                    f"{c['duration_s']:.1f} s; video total spikes "
                    f"{ctx['motion_metrics']['n_motion_spikes']}, max rolling 60 s "
                    f"{ctx['motion_metrics']['max_motion_spikes_rolling_60s']}."),
            near_transition=bool(np.isfinite(dabs) and dabs <= PROTOCOL_NEAR_TRANSITION_S),
            distance_transition=dtrans,
            question="Are these spikes motion/probe artifacts or genuine rapid width changes?",
            action="Inspect motion QC and frames in this interval; if motion-supported, consider excluding/down-weighting the interval before pulse fitting.",
            score_component="score_motion_artifacts")

    mot = ctx["motion_metrics"]
    if (mot.get("frac_rows_motion_spike", 0) >= 0.005 or
            mot.get("max_motion_spikes_rolling_60s", 0) >= 15 or
            mot.get("n_motion_spike_clusters_ge3", 0) >= 8):
        ws = mot.get("max_motion_spike_window_start_s", np.nan)
        we = mot.get("max_motion_spike_window_end_s", np.nan)
        mid = 0.5 * (ws + we) if np.isfinite(ws) and np.isfinite(we) else np.nan
        sev = "high" if mot.get("max_motion_spikes_rolling_60s", 0) >= 30 or \
              mot.get("frac_rows_motion_spike", 0) >= 0.010 else "medium"
        add_case(
            cases, "motion_artifact_burden", sev, video,
            time_s=mid, interval_start_s=ws, interval_end_s=we,
            primary_metric="max_motion_spikes_rolling_60s",
            primary_value=mot.get("max_motion_spikes_rolling_60s", np.nan), primary_unit="count",
            secondary_metric="frac_rows_motion_spike",
            secondary_value=mot.get("frac_rows_motion_spike", np.nan), secondary_unit="fraction",
            threshold="burden review when spike fraction>=0.5%, max rolling 60 s>=15, or >=8 clusters",
            detail=(f"Motion-spike burden is widespread: {mot['n_motion_spikes']} rows "
                    f"({100*mot['frac_rows_motion_spike']:.2f}% of rows), "
                    f"{mot['n_motion_spike_clusters_ge3']} clusters with >=3 spikes, "
                    f"max {mot['max_motion_spikes_rolling_60s']} spikes in 60 s."),
            near_transition=False, distance_transition=np.nan,
            question="Is motion contamination distributed across the video rather than confined to isolated clusters?",
            action="Review motion QC globally; prioritize robust fitting/exclusion rules or manual interval masks before parameter optimization.",
            score_component="score_motion_artifacts")

    # Low-evidence interval / burden.
    lev = ctx["low_evidence"]
    ev_frac = m.get("frac_rows_low_direct_evidence", np.nan)
    longest = lev.get("low_evidence_interval_duration_s", np.nan)
    if np.isfinite(longest) and longest >= LOW_EVIDENCE_CASE_MIN_S:
        st = lev["low_evidence_interval_start_s"]
        en = lev["low_evidence_interval_end_s"]
        mid = 0.5 * (st + en)
        dtrans, dabs = nearest_transition(mid, ctx["transitions"])
        sev = "high" if longest >= 60.0 or (np.isfinite(ev_frac) and ev_frac >= 0.30) else \
              "medium" if longest >= 20.0 else "low"
        add_case(
            cases, "low_evidence_interval", sev, video,
            time_s=mid, interval_start_s=st, interval_end_s=en,
            primary_metric="low_evidence_interval_duration_s", primary_value=longest, primary_unit="s",
            secondary_metric="frac_rows_low_direct_evidence",
            secondary_value=ev_frac, secondary_unit="fraction",
            threshold="5-s bins with >=50% low-evidence rows; report intervals >=10 s or burden frac>=20%",
            detail=(f"Longest sustained low-evidence regime {longest:.1f} s "
                    f"({st:.1f}-{en:.1f} s); mean marked-bin low fraction "
                    f"{fmt(lev.get('low_evidence_interval_mean_bin_frac'), 3)}; "
                    f"overall low-direct-evidence fraction {fmt(ev_frac, 3)}; "
                    f"mean fallback fraction {fmt(m.get('mean_fallback_fraction'), 3)}."),
            near_transition=bool(np.isfinite(dabs) and dabs <= PROTOCOL_NEAR_TRANSITION_S),
            distance_transition=dtrans,
            question="Is wall evidence genuinely absent here, or is the tracker/axis losing the correct wall?",
            action="Inspect frames and axis overlays; check whether the interval is setup/probe motion, a branch change, or a guide failure before deciding to exclude it.",
            score_component="score_low_evidence")
    elif np.isfinite(ev_frac) and ev_frac >= LOW_EVIDENCE_BURDEN_FRAC:
        add_case(
            cases, "low_evidence_burden", "medium", video,
            time_s=np.nan,
            primary_metric="frac_rows_low_direct_evidence", primary_value=ev_frac, primary_unit="fraction",
            secondary_metric="mean_fallback_fraction",
            secondary_value=m.get("mean_fallback_fraction", np.nan), secondary_unit="fraction",
            threshold="prominent burden when >=20% of rows have low direct evidence",
            detail=(f"No single >=10 s low-evidence regime, but {100*ev_frac:.1f}% of rows have "
                    "low direct evidence (evidence_fraction<0.5, non-finite evidence, or no non-fallback q)."),
            question="Is low evidence scattered throughout the video rather than localized?",
            action="Review the evidence/fallback time series and axis guide; decide whether sparse evidence biases pulse fits.",
            score_component="score_low_evidence")

    # Protocol uncertainty.
    action = str(pf.get("protocol_action", ""))
    conf = str(pf.get("protocol_confidence", "")).lower()
    review_status = str(pf.get("protocol_review_status", ""))
    protocol_case = False
    sev = "low"
    if conf == "low":
        protocol_case, sev = True, "high"
    elif action in {"replace_existing_mismatch", "replace_step_timing"}:
        protocol_case, sev = True, "high"
    elif action == "fill_missing_with_inferred" or action == "retain_copied_step_timing" or "step_timing" in review_status:
        protocol_case, sev = True, "medium"
    if protocol_case:
        step_coh = pf.get("protocol_spectral_step_mean_coherence", np.nan)
        best_coh = pf.get("protocol_spectral_best_mean_coherence", np.nan)
        step_impr = pf.get("protocol_spectral_step_improvement_over_copied", np.nan)
        best_frac = pf.get("protocol_spectral_best_window_fraction", np.nan)
        if np.isfinite(step_coh):
            p_metric, p_val, p_unit = "spectral_step_mean_coherence", step_coh, "coherence"
            s_metric, s_val, s_unit = "spectral_step_improvement_over_copied", step_impr, "coherence"
        else:
            p_metric, p_val, p_unit = "spectral_best_mean_coherence", best_coh, "coherence"
            s_metric, s_val, s_unit = "spectral_best_window_fraction", best_frac, "fraction"
        add_case(
            cases, "protocol_uncertainty", sev, video,
            time_s=np.nan, interval_start_s=0.0, interval_end_s=m.get("duration_s", np.nan),
            primary_metric=p_metric,
            primary_value=p_val, primary_unit=p_unit,
            secondary_metric=s_metric,
            secondary_value=s_val, secondary_unit=s_unit,
            threshold="protocol must be user_confirmed before optimization; low confidence or inferred/replaced/copied timing requires review",
            detail=(f"protocol_type={pf.get('protocol_type','')}; action={action or 'n/a'}; "
                    f"confidence={pf.get('protocol_confidence','n/a')}; review_status={review_status or 'n/a'}; "
                    f"source={pf.get('protocol_source','n/a')}; inferred_rpm={fmt(pf.get('protocol_spectral_inferred_rpm'),3)}; "
                    f"best_coherence={fmt(pf.get('protocol_spectral_best_mean_coherence'),3)}; "
                    f"best_window_fraction={fmt(pf.get('protocol_spectral_best_window_fraction'),3)}; "
                    f"step_mean_coherence={fmt(pf.get('protocol_spectral_step_mean_coherence'),3)}; "
                    f"step_improvement_over_copied={fmt(pf.get('protocol_spectral_step_improvement_over_copied'),3)}; "
                    f"user_confirmed={pf.get('protocol_user_confirmed')}."),
            question="Is the provisional pump rpm / segment timing correct for this video?",
            action="Compare the windowed spectrum and pulse-phase alignment with the experimental record; edit and confirm the protocol JSON before parameter tuning.",
            score_component="score_protocol_uncertainty")

    # Axis-guide / initialization evidence.
    selq = ax.get("axis_guide_selected_quality", np.nan)
    minq = ax.get("axis_guide_min_wall_quality", np.nan)
    reliable = ax.get("axis_guide_reliable", False)
    consistent = ax.get("axis_guide_slopes_consistent", False)
    if (not reliable) or (not consistent) or \
            (np.isfinite(selq) and selq < AXIS_QUALITY_LOW) or \
            (np.isfinite(minq) and minq < AXIS_MIN_QUALITY_LOW):
        if (not reliable) or (np.isfinite(selq) and selq < 0.30):
            sev = "high"
        elif (not consistent) or (np.isfinite(selq) and selq < AXIS_QUALITY_LOW) or \
                (np.isfinite(minq) and minq < AXIS_MIN_QUALITY_LOW):
            sev = "medium"
        else:
            sev = "low"
        add_case(
            cases, "axis_guide_quality", sev, video,
            primary_metric="axis_guide_selected_quality", primary_value=selq, primary_unit="quality",
            secondary_metric="axis_guide_min_wall_quality", secondary_value=minq, secondary_unit="quality",
            threshold="review when selected quality<0.45, unreliable, inconsistent slopes, or min wall quality<0.25",
            detail=(f"selected_wall={ax.get('axis_guide_selected_wall','n/a')}; "
                    f"selected_quality={fmt(selq,3)}; near={fmt(ax.get('axis_guide_near_quality'),3)}, "
                    f"far={fmt(ax.get('axis_guide_far_quality'),3)}; reliable={reliable}; "
                    f"slopes_consistent={consistent}; reason={ax.get('axis_guide_selection_reason','n/a')}."),
            question="Was the correct vessel wall/axis selected at initialization, and are the near/far slope estimates consistent?",
            action="Inspect axis-guide frames and tracking overlays; re-estimate the axis or mark early frames unreliable if initialization is wrong.",
            score_component="score_axis_guide")

    # Weak systolic-width QC coverage.
    sys_good = m.get("frac_cycles_sys_tier_good", np.nan)
    sys_low = m.get("frac_cycles_sys_tier_low_confidence", np.nan)
    sys_review = m.get("frac_cycles_sys_tier_review", np.nan)
    sys_nongood = (sys_review if np.isfinite(sys_review) else 0.0) + \
                  (sys_low if np.isfinite(sys_low) else 0.0)
    if (np.isfinite(sys_good) and sys_good < 0.90) or sys_nongood > 0.10:
        sev = "medium" if (np.isfinite(sys_good) and sys_good < 0.75) or \
              (np.isfinite(sys_low) and sys_low > 0.05) else "low"
        add_case(
            cases, "cycle_qc_coverage", sev, video,
            primary_metric="frac_cycles_sys_tier_good", primary_value=sys_good, primary_unit="fraction",
            secondary_metric="frac_cycles_sys_tier_non_good",
            secondary_value=sys_nongood, secondary_unit="fraction",
            threshold="review when systolic good-tier fraction<0.90 or non-good fraction>0.10",
            detail=(f"systolic tiers good/review/low = "
                    f"{fmt(sys_good,3)}/{fmt(sys_review,3)}/{fmt(sys_low,3)}; "
                    f"amplitude good fraction {fmt(m.get('frac_cycles_amp_tier_good'),3)}; "
                    f"artifact-contaminated cycle fraction {fmt(m.get('frac_cycles_artifact_contaminated'),3)}."),
            question="Are systolic/max-width extrema supported by direct evidence across enough cycles?",
            action="Review review/low-tier cycles and their local evidence windows before using systolic width as an optimization target.",
            score_component="score_cycle_qc_coverage")

    # Waveform-model caution for large low-rpm asymmetric/collapse-like signals.
    if waveform_model_caution(m, pf):
        add_case(
            cases, "waveform_model_caution", "medium", video,
            primary_metric="cycle_amp_pct_baseline_p95", primary_value=m.get("cycle_amp_pct_baseline_p95", np.nan), primary_unit="percent",
            secondary_metric="cycle_diastolic_drop_pct_baseline_p95",
            secondary_value=m.get("cycle_diastolic_drop_pct_baseline_p95", np.nan), secondary_unit="percent",
            threshold="median rpm<=7.5 with amplitude p95>=25% and diastolic-drop p95>=15% of cycle baseline",
            detail=(f"Large low-rpm waveform: median rpm {fmt(m.get('cycle_rpm_mean_median'),3)}, "
                    f"amplitude/baseline p95 {fmt(m.get('cycle_amp_pct_baseline_p95'),3)}%, "
                    f"diastolic drop p95 {fmt(m.get('cycle_diastolic_drop_pct_baseline_p95'),3)}%, "
                    f"median pulse SNR {fmt(m.get('median_cycle_pulse_snr'),3)}. This may reflect "
                    "negative-pressure collapse between pulses or a waveform-model limitation; it is not labelled an artifact."),
            question="Do the large asymmetric low-rpm waveforms represent physiological collapse/negative pressure or a limitation of the two-harmonic pulse model?",
            action="Physiological/model review: inspect fitted vs raw waveforms and diastolic-width interpretation; do not treat as tracking failure without visual evidence.",
            score_component="score_waveform_model_caution")

    # Low amplitude / noise-like pulsatility.
    if low_amplitude_pulsatility(m):
        add_case(
            cases, "low_amplitude_pulsatility", "medium" if (m.get("median_cycle_pulse_snr", 0) < 2.0 or
                                                             m.get("cycle_amp_pct_baseline_median", 99) < 1.0) else "low",
            video,
            primary_metric="median_cycle_pulse_snr", primary_value=m.get("median_cycle_pulse_snr", np.nan), primary_unit="ratio",
            secondary_metric="cycle_amp_pct_baseline_median",
            secondary_value=m.get("cycle_amp_pct_baseline_median", np.nan), secondary_unit="percent",
            threshold="median pulse SNR<3 and median amplitude<2% of cycle baseline",
            detail=(f"Pulsatility is weak/noise-like: median SNR {fmt(m.get('median_cycle_pulse_snr'),3)}, "
                    f"median amplitude {fmt(m.get('cycle_amp_pct_baseline_median'),3)}% of baseline, "
                    f"low-SNR cycle fraction {fmt(m.get('frac_cycles_low_snr'),3)}. Weak response can be physiological."),
            question="Is the vessel response genuinely weak, or is the pulse model locking onto drift/noise?",
            action="Review pulse fits against the protocol frequency and raw width trace; if amplitude is unreliable, prioritize baseline/width QC over waveform-derived metrics.",
            score_component="score_pulse_snr")

    return cases


# ---------------------------------------------------------------------------
# Per-video diagnostic figure
# ---------------------------------------------------------------------------
def plot_video_audit(video, rows, cyc, ref, proto_entry, step_cases, cases, metrics, out_path):
    rows = rows.sort_values("seconds")
    if len(cyc):
        cyc = cyc.sort_values("t_start_s")
    t = rows["seconds"].to_numpy(float)
    ref_w = ref["ref_width_px"]
    ref_ok = np.isfinite(ref_w) and ref_w != 0
    pct = lambda w: (w - ref_w) / ref_w * 100.0 if ref_ok else np.full(np.shape(w), np.nan, dtype=float)

    base = rows["pulse_baseline_width_px"].to_numpy(float)
    fit_ok = bool_array(rows.get("pulse_fit_valid"), False)
    m_base = fit_ok & np.isfinite(base)
    p_base = np.where(m_base, pct(base), np.nan)

    ev = rows["evidence_fraction"].to_numpy(float) if "evidence_fraction" in rows.columns else np.full(len(rows), np.nan)
    nf = rows["n_q_nonfallback"].to_numpy(float) if "n_q_nonfallback" in rows.columns else np.full(len(rows), np.nan)
    nq = rows["n_q_positions"].to_numpy(float) if "n_q_positions" in rows.columns else np.full(len(rows), np.nan)
    nfb = rows["n_fallback_q"].to_numpy(float) if "n_fallback_q" in rows.columns else np.zeros(len(rows))
    fb_frac = np.clip(safe_div(nfb, nq), 0.0, 1.0)
    pulse_in = bool_array(rows.get("qc_valid_pulse_input"), False)
    strict = bool_array(rows.get("qc_valid_primary"), False)
    spike = bool_array(rows.get("qc_motion_supported_width_spike"), False)

    fig, axes = plt.subplots(4, 1, figsize=(13, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.4, 1.0, 1.4]})

    # Panel 1: percent-change widths + sustained steps + rpm context.
    ax = axes[0]
    ax.plot(t, p_base, color="#1a1a1a", lw=1.3, label="baseline % change")
    if len(cyc):
        sys_t = cyc["t_systolic_s"].to_numpy(float)
        sys_w = cyc["width_systolic_px"].to_numpy(float)
        tier = cyc["qc_systolic_width_use_tier"].fillna("other").astype(str).to_numpy() if "qc_systolic_width_use_tier" in cyc.columns else np.full(len(cyc), "other")
        p_sys = pct(sys_w)
        good = tier == "good"
        review = tier == "review"
        low = ~good & ~review
        ax.scatter(sys_t[good], p_sys[good], s=8, marker="o", color="#2ca02c", alpha=0.75, label="systolic % (good)", rasterized=True)
        ax.scatter(sys_t[review], p_sys[review], s=8, marker="o", facecolors="none", edgecolors="#2ca02c", linewidths=0.7, alpha=0.8, label="systolic % (review)", rasterized=True)
        ax.scatter(sys_t[low], p_sys[low], s=8, marker="x", color="gray", alpha=0.7, label="systolic % (low)", rasterized=True)
    for rec in step_cases:
        ax.axvline(rec["t_s"], color="#d62728" if rec["delta_px"] > 0 else "#1f77b4",
                   lw=1.0, ls="--", alpha=0.75)
        ax.text(rec["t_s"], ax.get_ylim()[1] * 0.98 if ax.get_ylim()[1] else 1,
                f"{rec['abs_delta_pct_effective']:+.1f}%", rotation=90, fontsize=6,
                va="top", ha="right", color="#d62728" if rec["delta_px"] > 0 else "#1f77b4")
    ax.axhline(0, color="k", lw=0.5, alpha=0.4)
    ax.set_ylabel("width change vs ref (%)")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, ncol=3, loc="upper right")

    rpm_t = rows["protocol_rpm"].to_numpy(float) if "protocol_rpm" in rows.columns else np.array([])
    rpm_ok = np.isfinite(rpm_t) & np.isfinite(t)
    if rpm_ok.any():
        axr = ax.twinx()
        # step series from protocol_rpm changes
        tt = t[rpm_ok]
        rr = rpm_t[rpm_ok]
        order = np.argsort(tt)
        tt, rr = tt[order], rr[order]
        ch = np.concatenate(([True], rr[1:] != rr[:-1]))
        tc = tt[ch]
        rc = rr[ch]
        xs = np.concatenate(([tt[0]], tc, [tt[-1] + 0.1]))
        ys = np.concatenate(([rc[0]], rc, [rc[-1]]))
        axr.step(xs, ys, where="post", color="#9467bd", lw=0.9, alpha=0.65)
        axr.set_ylabel("protocol rpm", color="#9467bd", fontsize=8)
        axr.tick_params(axis="y", colors="#9467bd", labelsize=7)
        axr.set_ylim(0, max(30.0, np.nanmax(rr) * 1.15))

    # Panel 2: evidence / fallback / QC coverage in 5-s bins.
    ax = axes[1]
    bin_edges = np.arange(np.floor(np.nanmin(t) / 5.0) * 5.0,
                          np.ceil(np.nanmax(t) / 5.0) * 5.0 + 5.0 + 1e-9, 5.0)
    bc = []
    ev_med, fb_mean, pin_frac, strict_frac = [], [], [], []
    for i in range(len(bin_edges) - 1):
        mm = (t >= bin_edges[i]) & (t < bin_edges[i + 1])
        if mm.sum() < 3:
            continue
        bc.append(0.5 * (bin_edges[i] + bin_edges[i + 1]))
        evv = ev[mm]
        evv = evv[np.isfinite(evv)]
        ev_med.append(float(np.median(evv)) if len(evv) else np.nan)
        fb_mean.append(float(np.nanmean(fb_frac[mm])))
        pin_frac.append(float(pulse_in[mm].mean()))
        strict_frac.append(float(strict[mm].mean()))
    bc = np.asarray(bc)
    ax.plot(bc, ev_med, color="#1a1a1a", lw=1.2, label="evidence_fraction (median)")
    ax.plot(bc, fb_mean, color="#ff7f0e", lw=1.0, label="fallback fraction (mean)")
    ax.plot(bc, pin_frac, color="#1f77b4", lw=1.0, label="pulse-input fraction")
    ax.plot(bc, strict_frac, color="#2ca02c", lw=0.9, ls="--", label="strict-valid fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("fraction / evidence")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, ncol=4, loc="upper right")

    # Panel 3: motion-spike density and artifact burden.
    ax = axes[2]
    spike_t = t[spike & np.isfinite(t)]
    if len(spike_t):
        counts, edges = np.histogram(spike_t, bins=bin_edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.bar(centers, counts, width=4.8, color="#d62728", alpha=0.55,
               label="motion-supported spikes / 5 s")
    # cycle artifact burden in 30-s bins
    if len(cyc) and "qc_artifact_contaminated" in cyc.columns:
        art = bool_array(cyc["qc_artifact_contaminated"], False)
        ct = cyc["t_start_s"].to_numpy(float) + 0.5 * cyc["duration_s"].to_numpy(float)
        edges30 = np.arange(np.floor(np.nanmin(t) / 30.0) * 30.0,
                            np.ceil(np.nanmax(t) / 30.0) * 30.0 + 30.0 + 1e-9, 30.0)
        afrac, ac = [], []
        for i in range(len(edges30) - 1):
            mm = (ct >= edges30[i]) & (ct < edges30[i + 1])
            if mm.sum() >= 1:
                ac.append(0.5 * (edges30[i] + edges30[i + 1]))
                afrac.append(float(art[mm].mean()))
        if ac:
            ax.plot(ac, afrac, color="#7f3c8d", lw=1.2, marker="o", ms=2,
                    label="artifact-contaminated cycle fraction / 30 s")
            ax.set_ylim(0, max(1.0, np.nanmax(afrac) * 1.2))
    ax.set_ylabel("motion / artifact")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, ncol=2, loc="upper right")

    # Panel 4: cycle amplitude % and QC tier / low-SNR markers.
    ax = axes[3]
    if len(cyc):
        cbase = cyc["qc_cycle_baseline_px"].to_numpy(float) if "qc_cycle_baseline_px" in cyc.columns else np.full(len(cyc), np.nan)
        amp = cyc["pulse_amplitude_px"].to_numpy(float) if "pulse_amplitude_px" in cyc.columns else np.full(len(cyc), np.nan)
        ct = cyc["t_start_s"].to_numpy(float) + 0.5 * cyc["duration_s"].to_numpy(float)
        amp_pct = amp / cbase * 100.0
        tier = cyc["qc_pulse_amplitude_use_tier"].fillna("other").astype(str).to_numpy() if "qc_pulse_amplitude_use_tier" in cyc.columns else np.full(len(cyc), "other")
        low_snr = bool_array(cyc.get("qc_low_snr"), False) if "qc_low_snr" in cyc.columns else np.zeros(len(cyc), dtype=bool)
        for tv, color in [("good", "#2ca02c"), ("review", "#ff7f0e"), ("low_confidence", "#d62728")]:
            mm = (tier == tv) & np.isfinite(amp_pct)
            ax.scatter(ct[mm], amp_pct[mm], s=10, marker="o", color=color,
                       alpha=0.75, label=f"amplitude % ({tv})", rasterized=True)
        mm = np.isfinite(amp_pct) & low_snr
        ax.scatter(ct[mm], amp_pct[mm], s=18, marker="x", color="k", alpha=0.8,
                   label="low SNR", rasterized=True)
        ax.set_ylabel("pulse amplitude (% baseline)")
    else:
        ax.text(0.5, 0.5, "no cycles", transform=ax.transAxes, ha="center")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    ax.set_xlabel("time (s)")

    # Title with concise audit context; keep details in CSV/report.
    score = metrics.get("audit_priority_score", np.nan)
    tier_audit = metrics.get("audit_priority_tier", "")
    mi_score = metrics.get("measurement_integrity_score", np.nan)
    mc_score = metrics.get("model_protocol_caution_score", np.nan)
    focus = metrics.get("primary_optimization_focus", "")
    reason_items = [r.strip() for r in
                    str(metrics.get("primary_audit_reasons", "")).split(";")
                    if r.strip()]
    reason_text = textwrap.shorten("; ".join(reason_items[:2]), width=105,
                                   placeholder="...") if reason_items else "no scored review triggers"
    title = (f"{video}\n"
             f"{tier_audit} | total {fmt(score, 1)} | "
             f"MI {fmt(mi_score, 1)} | MC {fmt(mc_score, 1)} | "
             f"ref {fmt(ref_w, 1)} px | focus: {focus}\n"
             f"top: {reason_text}")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Overview figure
# ---------------------------------------------------------------------------
def plot_overview(summary, out_path):
    df = summary.sort_values(["audit_priority_score", "video"],
                             ascending=[False, True]).reset_index(drop=True)
    component_order = (MEASUREMENT_SCORE_COMPONENTS +
                       MODEL_PROTOCOL_SCORE_COMPONENTS)
    component_labels = [c.replace("score_", "").replace("_", " ")
                        for c in component_order]
    comp = df[component_order].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    max_points = np.asarray([SCORE_COMPONENT_MAX_POINTS[c]
                             for c in component_order], dtype=float)
    norm = np.clip(comp.to_numpy(float) / max_points[None, :], 0.0, 1.0)

    fig, (axb, axh) = plt.subplots(
        1, 2, figsize=(15, max(6, 0.28 * len(df) + 2)),
        gridspec_kw={"width_ratios": [1.15, 1.9]})

    # Left: grouped measurement-integrity vs model/protocol-caution scores.
    y = np.arange(len(df))
    mi = df["measurement_integrity_score"].fillna(0.0).to_numpy(float)
    mc = df["model_protocol_caution_score"].fillna(0.0).to_numpy(float)
    axb.barh(y, mi, color="#4C78A8", label="measurement integrity")
    axb.barh(y, mc, left=mi, color="#F58518",
             label="model/protocol caution")
    axb.set_yticks(y)
    axb.set_yticklabels(df["video"], fontsize=7)
    axb.invert_yaxis()
    axb.set_xlim(0, max(5.0, float(np.max(mi + mc)) * 1.30))
    axb.set_xlabel("score")
    n_high = int((df["audit_priority_tier"] == "high").sum())
    n_med = int((df["audit_priority_tier"] == "medium").sum())
    n_low = int((df["audit_priority_tier"] == "low").sum())
    axb.set_title(f"Grouped audit scores — high {n_high}, medium {n_med}, low {n_low}")
    axb.grid(True, axis="x", alpha=0.25)
    tier_colors = {"high": "#d62728", "medium": "#ff7f0e", "low": "#4d9f4d"}
    for i, (total, tier) in enumerate(zip(mi + mc, df["audit_priority_tier"])):
        axb.text(total + 0.08, i, f"{total:.1f} {tier}", va="center",
                 fontsize=7, color=tier_colors.get(tier, "black"))
    axb.legend(loc="lower right", fontsize=8)

    # Right: component heatmap grouped measurement | model/protocol.
    im = axh.imshow(norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    axh.set_xticks(range(len(component_labels)))
    axh.set_xticklabels(component_labels, rotation=35, ha="right", fontsize=8)
    axh.set_yticks(range(len(df)))
    axh.set_yticklabels(df["video"], fontsize=7)
    axh.axvline(len(MEASUREMENT_SCORE_COMPONENTS) - 0.5, color="black", lw=1.2)
    axh.set_title("Score components as fraction of max "
                  "(left of line = measurement; right = model/protocol)")
    fig.colorbar(im, ax=axh, fraction=0.03, pad=0.02,
                 label="fraction of component max")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(summary, cases, out_dir):
    df = summary.sort_values(["audit_priority_score", "video"],
                             ascending=[False, True])
    lines = [
        "# Batch optimization audit report",
        "",
        "Generated by `modern_prototype/audit_batch_optimization.py`. This is a "
        "triage pack for visual review and measurement validation; scores are "
        "transparent additive points, not probabilities or truth labels.",
        "",
        f"- Videos audited: {len(df)}",
        f"- Review cases: {len(cases)}",
        f"- High priority: {int((df['audit_priority_tier'] == 'high').sum())}",
        f"- Medium priority: {int((df['audit_priority_tier'] == 'medium').sum())}",
        f"- Low priority: {int((df['audit_priority_tier'] == 'low').sum())}",
        "",
        "## High-priority videos",
        "",
    ]
    high = df[df["audit_priority_tier"] == "high"]
    if len(high) == 0:
        lines.append("None.")
    else:
        for _, r in high.iterrows():
            lines.append(f"### {r['video']} — score {r['audit_priority_score']:.2f}")
            lines.append(
                f"- Groups: measurement_integrity={r['measurement_integrity_score']:.1f}, "
                f"model_protocol_caution={r['model_protocol_caution_score']:.1f}; "
                f"focus: {r['primary_optimization_focus']}")
            lines.append(f"- Reasons: {r['primary_audit_reasons']}")
            lines.append("")
    lines += ["## Medium-priority videos", ""]
    med = df[df["audit_priority_tier"] == "medium"]
    if len(med) == 0:
        lines.append("None.")
    else:
        for _, r in med.iterrows():
            lines.append(
                f"- **{r['video']}** — score {r['audit_priority_score']:.2f} "
                f"(MI {r['measurement_integrity_score']:.1f}, "
                f"MC {r['model_protocol_caution_score']:.1f}, "
                f"focus: {r['primary_optimization_focus']}): "
                f"{r['primary_audit_reasons']}")
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- Widths are pixel units; percent changes are within-video and not mm-calibrated.",
        "- `measurement_integrity_score` sums sustained-step, motion-artifact, low-evidence, axis-guide and cycle-QC scores.",
        "- `model_protocol_caution_score` sums pulse-SNR, protocol-uncertainty and waveform-model scores.",
        "- `audit_priority_score` remains the sum of all component scores for backwards compatibility.",
        "- Tier logic: high if measurement_integrity>=7 or sustained_step>=5 or motion_artifacts>=4; else medium if measurement_integrity>=4 or model_protocol_caution>=5; else low.",
        "- Protocol uncertainty scores specific low-confidence/inferred/replaced/copied timing only; `user_confirmed=false` alone adds 0.",
        "- Sustained steps and waveform cautions are review triggers, not artifact labels.",
        "- See `optimization_audit_metadata.json` for exact thresholds, grouped scores and focus mapping.",
        "",
    ]
    path = out_dir / "optimization_audit_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main per-video analysis
# ---------------------------------------------------------------------------
def analyze_video(video, rows, cyc, proto_entry, axis_payload,
                  batch_validation_map, dilation_index_map):
    rows = rows.sort_values("seconds").reset_index(drop=True)
    t = rows["seconds"].to_numpy(float)
    duration = float(np.nanmax(t) - np.nanmin(t)) if len(t) else np.nan

    # Row fractions.
    n_rows = int(len(rows))
    pulse_in = bool_array(rows.get("qc_valid_pulse_input"), False)
    strict = bool_array(rows.get("qc_valid_primary"), False)
    fit_valid = bool_array(rows.get("pulse_fit_valid"), False)
    spike = bool_array(rows.get("qc_motion_supported_width_spike"), False)
    ev = rows["evidence_fraction"].to_numpy(float) if "evidence_fraction" in rows.columns else np.full(n_rows, np.nan)
    nf = rows["n_q_nonfallback"].to_numpy(float) if "n_q_nonfallback" in rows.columns else np.full(n_rows, np.nan)
    nq = rows["n_q_positions"].to_numpy(float) if "n_q_positions" in rows.columns else np.full(n_rows, np.nan)
    nfb = rows["n_fallback_q"].to_numpy(float) if "n_fallback_q" in rows.columns else np.zeros(n_rows)
    fallback_frac = np.clip(safe_div(nfb, nq), 0.0, 1.0)
    finite_ev = np.isfinite(ev)
    zero_ev = (~finite_ev) | (ev <= 0) | (nf <= 0)
    low_direct = (~finite_ev) | (ev < LOW_EVIDENCE_THRESHOLD) | (nf <= 0)
    ev_lt_05 = finite_ev & (ev < LOW_EVIDENCE_THRESHOLD)

    # Motion.
    mot, motion_clusters = motion_metrics(t, spike)

    # Low evidence.
    lev = low_evidence_intervals(t, low_direct)

    # Cycles.
    cm = cycle_metrics(cyc)

    # Reference width.
    ref = reference_width(rows)

    # Protocol / axis.
    pf = protocol_summary_fields(proto_entry)
    transitions = protocol_transitions(proto_entry)
    ax = axis_guide_fields(axis_payload, video)

    # Sustained steps.
    fit_base = fit_valid & np.isfinite(rows["pulse_baseline_width_px"].to_numpy(float))
    step_t = t[fit_base]
    step_y = rows["pulse_baseline_width_px"].to_numpy(float)[fit_base]
    noise = baseline_noise_scale(step_t, step_y, cm.get("median_cycle_resid_mad_px", np.nan))
    step_candidates = sustained_step_candidates(step_t, step_y, ref["ref_width_px"], noise, transitions)
    step_cases = select_step_cases(step_candidates)
    step_pos = largest_steps(step_candidates, "pos")
    step_neg = largest_steps(step_candidates, "neg")

    metrics = {
        "video": video,
        "duration_s": duration,
        "t_start_s": float(np.nanmin(t)) if len(t) else np.nan,
        "t_end_s": float(np.nanmax(t)) if len(t) else np.nan,
        "n_rows": n_rows,
        "frac_rows_pulse_input_valid": frac_true(pulse_in, n_rows),
        "frac_rows_strict_valid": frac_true(strict, n_rows),
        "frac_rows_fit_valid": frac_true(fit_valid, n_rows),
        "evidence_mean": float(np.nanmean(ev)) if finite_ev.any() else np.nan,
        "evidence_median": float(np.nanmedian(ev)) if finite_ev.any() else np.nan,
        "frac_rows_evidence_lt_0_5": frac_true(ev_lt_05, n_rows),
        "frac_rows_evidence_nonfinite": frac_true(~finite_ev, n_rows),
        "frac_rows_zero_evidence": frac_true(zero_ev, n_rows),
        "frac_rows_low_direct_evidence": frac_true(low_direct, n_rows),
        "mean_fallback_fraction": float(np.nanmean(fallback_frac)) if len(fallback_frac) else np.nan,
        "median_fallback_fraction": float(np.nanmedian(fallback_frac)) if len(fallback_frac) else np.nan,
        "n_q_positions_median": finite_median(nq),
        **mot,
        **lev,
        **cm,
        **pf,
        **ax,
        "reference_width_px": ref["ref_width_px"],
        "reference_window_s": ref["ref_window_s"],
        "reference_window_label": ref["ref_window_label"],
        "baseline_pct_change_p05": float(np.nanpercentile((rows['pulse_baseline_width_px'].to_numpy(float)-ref['ref_width_px'])/ref['ref_width_px']*100,5)) if np.isfinite(ref['ref_width_px']) and fit_valid.any() else np.nan,
        "baseline_pct_change_p95": float(np.nanpercentile((rows['pulse_baseline_width_px'].to_numpy(float)-ref['ref_width_px'])/ref['ref_width_px']*100,95)) if np.isfinite(ref['ref_width_px']) and fit_valid.any() else np.nan,
        "baseline_noise_scale_px": noise,
        "n_step_candidates": int(len(step_candidates)),
        "n_significant_step_candidates": int(sum(step_significant(r) for r in step_candidates)),
    }

    # Largest positive/negative step summary fields.
    for sign, rec in [("pos", step_pos), ("neg", step_neg)]:
        p = f"step_{sign}_"
        metrics[p + "t_s"] = rec["t_s"] if rec else np.nan
        metrics[p + "delta_px"] = rec["delta_px"] if rec else np.nan
        metrics[p + "delta_pct_pre"] = rec["delta_pct_pre"] if rec else np.nan
        metrics[p + "delta_pct_ref"] = rec["delta_pct_ref"] if rec else np.nan
        metrics[p + "noise_ratio"] = rec["noise_ratio"] if rec else np.nan
        metrics[p + "pre_median_px"] = rec["pre_median_px"] if rec else np.nan
        metrics[p + "post_median_px"] = rec["post_median_px"] if rec else np.nan
        metrics[p + "n_pre"] = rec["n_pre"] if rec else np.nan
        metrics[p + "n_post"] = rec["n_post"] if rec else np.nan
        metrics[p + "distance_to_protocol_transition_s"] = rec["distance_to_protocol_transition_s"] if rec else np.nan
        metrics[p + "abs_distance_to_protocol_transition_s"] = rec["abs_distance_to_protocol_transition_s"] if rec else np.nan
        metrics[p + "near_protocol_transition"] = bool(rec["near_protocol_transition"]) if rec else False

    # Optional cross-checks.
    if video in dilation_index_map:
        metrics["dilation_index_ref_width_px"] = fnum(dilation_index_map[video].get("ref_width_px"))
        metrics["ref_width_abs_diff_vs_dilation_index_px"] = \
            abs(metrics["reference_width_px"] - metrics["dilation_index_ref_width_px"]) \
            if np.isfinite(metrics["reference_width_px"]) and np.isfinite(metrics["dilation_index_ref_width_px"]) else np.nan
    if video in batch_validation_map:
        metrics["batch_validation_status"] = batch_validation_map[video]

    # Score components.
    scores = {
        "score_sustained_step": min(8, step_points(step_pos) + step_points(step_neg)),
        "score_motion_artifacts": score_motion(mot),
        "score_low_evidence": score_low_evidence(metrics, metrics["frac_rows_low_direct_evidence"], metrics["mean_fallback_fraction"]),
        "score_pulse_snr": score_pulse_snr(cm),
        "score_protocol_uncertainty": score_protocol(pf),
        "score_axis_guide": score_axis(ax),
        "score_cycle_qc_coverage": score_cycle_qc(cm),
        "score_waveform_model_caution": 1 if waveform_model_caution(cm, pf) else 0,
    }
    metrics.update(scores)
    measurement_score, model_protocol_score = grouped_priority_scores(scores)
    metrics["measurement_integrity_score"] = measurement_score
    metrics["model_protocol_caution_score"] = model_protocol_score
    metrics["audit_priority_score"] = float(sum(scores.values()))
    metrics["audit_priority_tier"] = audit_priority_tier(
        scores, measurement_score, model_protocol_score)
    metrics["primary_optimization_focus"] = primary_optimization_focus(scores)

    # Reasons: component scores plus the dominant numeric driver.
    reasons = []
    comp_order = sorted(SCORE_COMPONENTS, key=lambda c: scores[c], reverse=True)
    for comp in comp_order:
        if scores[comp] <= 0:
            continue
        if comp == "score_sustained_step":
            parts = []
            for sign, rec in [("+", step_pos), ("-", step_neg)]:
                if rec is not None and step_points(rec) > 0:
                    parts.append(f"{sign}{abs(rec['abs_delta_pct_effective']):.1f}% at {rec['t_s']:.0f}s")
            reasons.append(f"sustained step {'/'.join(parts)} (score {scores[comp]:g})")
        elif comp == "score_motion_artifacts":
            reasons.append(f"motion spikes n={mot.get('n_motion_spikes',0)}, max60={mot.get('max_motion_spikes_rolling_60s',0)} (score {scores[comp]:g})")
        elif comp == "score_low_evidence":
            longest = metrics.get("low_evidence_interval_duration_s", np.nan)
            longest_txt = f"{longest:.1f}s" if np.isfinite(longest) else "n/a"
            reasons.append(f"low evidence frac={fmt(metrics.get('frac_rows_low_direct_evidence'),3)}, longest={longest_txt} (score {scores[comp]:g})")
        elif comp == "score_pulse_snr":
            reasons.append(f"pulse SNR med={fmt(cm.get('median_cycle_pulse_snr'),2)}, low-SNR frac={fmt(cm.get('frac_cycles_low_snr'),2)} (score {scores[comp]:g})")
        elif comp == "score_protocol_uncertainty":
            reasons.append(f"protocol {pf.get('protocol_action') or pf.get('protocol_confidence') or 'unconfirmed'} (score {scores[comp]:g})")
        elif comp == "score_axis_guide":
            reasons.append(f"axis guide q={fmt(ax.get('axis_guide_selected_quality'),2)}, reliable={ax.get('axis_guide_reliable')}, consistent={ax.get('axis_guide_slopes_consistent')} (score {scores[comp]:g})")
        elif comp == "score_cycle_qc_coverage":
            rev = cm.get("frac_cycles_sys_tier_review", np.nan)
            low = cm.get("frac_cycles_sys_tier_low_confidence", np.nan)
            nongood = (rev if np.isfinite(rev) else 0.0) + (low if np.isfinite(low) else 0.0)
            reasons.append(f"systolic QC good={fmt(cm.get('frac_cycles_sys_tier_good'),2)}, non-good={fmt(nongood,2)} (score {scores[comp]:g})")
        elif comp == "score_waveform_model_caution":
            reasons.append(f"large low-rpm waveform amp_p95={fmt(cm.get('cycle_amp_pct_baseline_p95'),1)}% (model/physiology review, score {scores[comp]:g})")
    metrics["primary_audit_reasons"] = "; ".join(reasons[:5])

    ctx = {
        "metrics": metrics,
        "protocol_fields": pf,
        "axis_fields": ax,
        "transitions": transitions,
        "step_cases": step_cases,
        "motion_clusters": motion_clusters,
        "motion_metrics": mot,
        "low_evidence": lev,
        "audit_priority_score": metrics["audit_priority_score"],
        "audit_priority_tier": metrics["audit_priority_tier"],
        "primary_audit_reasons": metrics["primary_audit_reasons"],
    }
    cases = build_cases(video, ctx)
    return metrics, cases, step_cases


def load_optional_map(path, key_col="video"):
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path, low_memory=False)
    if key_col not in df.columns:
        return {}
    return {str(k): v for k, v in df.set_index(key_col).to_dict("index").items()}


def batch_validation_status_map(path):
    if path is None or not Path(path).exists():
        return {}
    df = pd.read_csv(path, low_memory=False)
    if "video" not in df.columns or "status" not in df.columns:
        return {}
    out = {}
    for video, grp in df.groupby("video"):
        statuses = sorted(set(str(x) for x in grp["status"].dropna()))
        out[str(video)] = ";".join(statuses)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    ap.add_argument("--cycles", type=Path, default=DEFAULT_CYCLES)
    ap.add_argument("--protocol-json", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--axis-guides", type=Path, default=DEFAULT_AXIS_GUIDES)
    ap.add_argument("--batch-validation", type=Path, default=DEFAULT_BATCH_VALIDATION)
    ap.add_argument("--dilation-index", type=Path, default=DEFAULT_DILATION_INDEX)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading rows: {args.rows}")
    rows = pd.read_csv(args.rows, low_memory=False)
    print(f"reading cycles: {args.cycles}")
    cyc = pd.read_csv(args.cycles, low_memory=False)
    proto = json.loads(args.protocol_json.read_text(encoding="utf-8"))
    proto_videos = proto.get("videos", {})
    axis_payload = json.loads(args.axis_guides.read_text(encoding="utf-8")) if args.axis_guides and args.axis_guides.exists() else {}
    dilation_index_map = load_optional_map(args.dilation_index)
    batch_validation_map = batch_validation_status_map(args.batch_validation)

    cyc_map = {str(v): g for v, g in cyc.groupby("video", sort=False)} if len(cyc) else {}

    summary_rows = []
    all_cases = []
    fig_paths = []
    video_contexts = {}

    for video, rsub in rows.groupby("video", sort=True):
        video = str(video)
        csub = cyc_map.get(video, cyc.iloc[0:0])
        proto_entry = proto_videos.get(video)
        print(f"auditing {video}: rows={len(rsub)} cycles={len(csub)}")
        metrics, cases, step_cases = analyze_video(
            video, rsub, csub, proto_entry, axis_payload,
            batch_validation_map, dilation_index_map)
        summary_rows.append(metrics)
        for c in cases:
            all_cases.append(c)
        video_contexts[video] = {
            "rows": rsub,
            "cyc": csub,
            "proto_entry": proto_entry,
            "step_cases": step_cases,
            "cases": cases,
            "metrics": metrics,
        }

    summary = pd.DataFrame(summary_rows)
    # Ensure deterministic column order: metrics then scores/tiers.
    front = ["video", "audit_priority_score", "audit_priority_tier",
             "measurement_integrity_score", "model_protocol_caution_score",
             "primary_optimization_focus", "primary_audit_reasons"]
    score_cols = [c for c in summary.columns if c.startswith("score_")]
    other = [c for c in summary.columns if c not in front + score_cols]
    summary = summary[front + score_cols + other]
    summary_path = args.output_dir / "optimization_audit_video_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {summary_path} ({len(summary)} videos)")

    cases_df = pd.DataFrame(all_cases)
    case_cols = [
        "case_id", "case_type", "severity", "video", "time_s",
        "interval_start_s", "interval_end_s", "interval_duration_s",
        "near_protocol_transition", "distance_to_protocol_transition_s",
        "primary_metric", "primary_value", "primary_unit",
        "secondary_metric", "secondary_value", "secondary_unit",
        "threshold", "detail", "recommended_visual_review_question",
        "suggested_next_action", "score_component",
    ]
    if len(cases_df):
        for c in case_cols:
            if c not in cases_df.columns:
                cases_df[c] = np.nan
        cases_df = cases_df[case_cols].copy()
        cases_df["_severity_rank"] = cases_df["severity"].map(TIER_ORDER).fillna(9)
        cases_df = cases_df.sort_values(
            ["video", "_severity_rank", "time_s"], na_position="last") \
            .drop(columns=["_severity_rank"])
    else:
        cases_df = pd.DataFrame(columns=case_cols)
    cases_path = args.output_dir / "optimization_audit_review_cases.csv"
    cases_df.to_csv(cases_path, index=False)
    print(f"wrote {cases_path} ({len(cases_df)} cases)")

    # Per-video diagnostic figures.
    for video in sorted(video_contexts):
        ctx = video_contexts[video]
        out = args.output_dir / f"fig_optimization_audit_{video}.png"
        plot_video_audit(video, ctx["rows"], ctx["cyc"],
                         reference_width(ctx["rows"]), ctx["proto_entry"],
                         ctx["step_cases"], ctx["cases"], ctx["metrics"], out)
        fig_paths.append(out)
        print(f"wrote {out.name}")

    overview_path = args.output_dir / "optimization_audit_overview.png"
    plot_overview(summary, overview_path)
    print(f"wrote {overview_path}")

    report_path = write_report(summary, cases_df, args.output_dir)
    print(f"wrote {report_path}")

    metadata = {
        "method": {
            "description": "Transparent triage audit for batch wall-echo pulse outputs. Additive point scores prioritize videos/intervals for visual review; they are not artifact classifications or probabilities.",
            "script": str(Path(__file__).name),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "inputs": {
            "rows": str(args.rows),
            "cycles_qc": str(args.cycles),
            "protocol_json": str(args.protocol_json),
            "axis_guides": str(args.axis_guides),
            "batch_validation": str(args.batch_validation),
            "dilation_index": str(args.dilation_index),
            "output_dir": str(args.output_dir),
        },
        "definitions": {
            "reference_width": "median pulse_baseline_width_px over finite baseline rows with pulse_fit_valid==1 in first 30 s; fallback first 20% of video if <10 valid rows; else all valid rows (same as dilation plots).",
            "percent_change": "(width_px - reference_width_px) / reference_width_px * 100; within-video only, not mm-calibrated.",
            "low_direct_evidence_row": "evidence_fraction non-finite OR evidence_fraction<0.5 OR n_q_nonfallback<=0.",
            "zero_evidence_row": "evidence_fraction non-finite OR evidence_fraction<=0 OR n_q_nonfallback<=0.",
            "fallback_fraction": "per-row n_fallback_q / n_q_positions clipped to [0,1]; summary reports mean and median.",
            "low_evidence_interval": "5-s bins; a bin is low when >=50% of analysed rows are low-direct-evidence and the bin has >=3 rows. Marked bins are merged allowing one unmarked bin; longest merged regime is reported.",
            "motion_spike": "qc_motion_supported_width_spike==1. Rolling maximum counts spikes in [t, t+60 s] windows starting at spike times.",
            "motion_cluster": "spike times separated by <=5 s are clustered; cases require n>=3 and (duration>=2 s or n>=5).",
            "sustained_step": "candidate centres every 1 s; compare medians of fit-valid pulse_baseline_width_px in [tc-13s,tc-1s] vs [tc+1s,tc+13s] (12 s windows, 2 s gap). Requires >=20 samples and >=8 s span per side. Noise scale is max(MAD of baseline after ~5 s rolling-median detrend, median cycle resid_mad_px).",
            "protocol_transition": "times where consecutive protocol segment rpm changes; distance is signed tc - nearest transition.",
            "waveform_model_caution": "median cycle rpm<=7.5, pulse_amplitude/qc_cycle_baseline p95>=25%, and diastolic drop p95>=15%; physiological/model review, not an artifact label.",
            "low_amplitude_pulsatility": "median cycle pulse SNR<3 and median pulse amplitude<2% of cycle baseline.",
            "measurement_integrity_score": "score_sustained_step + score_motion_artifacts + score_low_evidence + score_axis_guide + score_cycle_qc_coverage.",
            "model_protocol_caution_score": "score_pulse_snr + score_protocol_uncertainty + score_waveform_model_caution.",
            "audit_priority_score": "sum of all eight component scores, i.e. measurement_integrity_score + model_protocol_caution_score, retained for backwards compatibility.",
            "primary_optimization_focus": "concise label(s) mapped from dominant score components; a focus is included when its component-point sum is within 1 point of the maximum focus sum and at least 2 points, otherwise the top focus/ties are used; no positive score gives 'routine validation'.",
        },
        "thresholds": {
            "step_case": "case if |pct_pre|>=5%, or |pct_pre|>=2.5% with noise ratio>=3, or |pct_ref|>=5% with noise ratio>=2; max 3 cases/video, largest positive and negative preferred, >=45 s separation for extras.",
            "step_score_points": "4 if |pct|>=10 and noise ratio>=3; 3 if |pct|>=5 and ratio>=2; 2 if |pct|>=3 and ratio>=3; 1 if |pct|>=2 and ratio>=5; summed for largest pos+neg and capped at 8.",
            "motion_score_points": "4 if spike fraction>=1% or max60>=30; 3 if frac>=0.5% or max60>=15 or >=8 clusters; 2 if frac>=0.2% or max60>=8 or >=4 clusters; 1 if >=3 spikes or max60>=3.",
            "low_evidence_score_points": "4 if low-evidence row frac>=40% or longest>=60 s; 3 if >=20% or >=30 s; 2 if >=10% or >=10 s or mean fallback>=20%; 1 if >=3% or fallback>=10%.",
            "pulse_snr_score_points": "4 if median SNR<2 or low-SNR frac>=70%; 3 if SNR<3 or frac>=40%; 2 if frac>=20% or amplitude good<80%; 1 if frac>=10% or amplitude good<90%.",
            "protocol_score_points": "0 for user_confirmed==false alone; +2 for low spectral confidence or fill_missing_with_inferred/replace_existing_mismatch/replace_step_timing; +1 for retain_copied_step_timing or step_timing review status; cap 4.",
            "axis_score_points": "3 if guide unreliable or slopes inconsistent; +3/+2/+1 for selected quality <0.30/<0.45/<0.60; +1 if min wall quality<0.25 and selected quality<0.60; cap 4.",
            "cycle_qc_score_points": "3 if systolic good<70% or low>5%; 2 if good<80% or non-good>25%; 1 if good<90% or non-good>10%.",
            "waveform_model_score_points": "1 when waveform_model_caution criteria are met.",
            "score_component_max_points": {k: SCORE_COMPONENT_MAX_POINTS[k] for k in SCORE_COMPONENTS},
            "audit_tiers": "high if measurement_integrity_score>=7 OR score_sustained_step>=5 OR score_motion_artifacts>=4; else medium if measurement_integrity_score>=4 OR model_protocol_caution_score>=5; else low. Model/protocol caution can elevate to medium but cannot make a video high by itself.",
            "optimization_focus_mapping": {k: list(v) for k, v in FOCUS_COMPONENTS.items()},
        },
        "score_components": SCORE_COMPONENT_DOCS,
        "caveats": [
            "This is a triage audit, not a classifier of truth; all cases require visual review.",
            "Widths are pixel units and percent changes are within-video only; no mm calibration is applied.",
            "Sustained baseline steps can be real physiological/protocol/drug effects or branch/probe changes; wording intentionally says 'requires visual review'.",
            "Low-rpm large asymmetric waveforms may reflect negative-pressure collapse; they are flagged as waveform/model caution, not failure.",
            "Systolic/max width and baseline are primary; diastolic/min width is secondary and more uncertain.",
            "Protocol entries are provisional unless user_confirmed is true; all current entries are user_confirmed=false, but unconfirmed status alone adds no protocol score.",
            "Audit tiers are driven primarily by measurement_integrity_score; model_protocol_caution_score can raise a video to medium when substantial (>=5) but cannot make it high by itself.",
            "The 5-s-bin low-evidence interval measure intentionally captures sustained regimes and can merge intermittent low-evidence periods separated by <=5 s.",
        ],
        "outputs": {
            "summary": summary_path.name,
            "review_cases": cases_path.name,
            "overview": overview_path.name,
            "report": report_path.name,
            "per_video_figures": [p.name for p in fig_paths],
            "metadata": "optimization_audit_metadata.json",
        },
    }
    meta_path = args.output_dir / "optimization_audit_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"wrote {meta_path}")
    print(f"done: {len(fig_paths)} audit figures, {len(summary)} videos, {len(cases_df)} cases")


if __name__ == "__main__":
    main()
