#!/usr/bin/env python
"""Cycle-level QC postprocessor for the full-video pulse analysis.

Read-only with respect to existing fits/measurements: this script consumes
``wall_echo_axis_fullvideo_pulse_rows.csv.gz`` and
``wall_echo_axis_fullvideo_pulse_cycles.csv`` and writes NEW files under
``results/wall_echo_axis_fullvideo/pulse_analysis/cycle_qc/``.  No existing
column or output is modified.

Purpose
-------
The cycle table stores fitted systolic/diastolic widths, but a fitted extremum
can be supported mostly by the pulse model/interpolation rather than by direct
wall evidence on nearby raw rows (e.g. Day-1 cycle 464: fitted systolic width
~54 px at a row whose ``evidence_fraction`` is 0.0).  Conversely, nitroglycerin
rows can be ``quality_flag == "ok"`` yet hard-excluded from pulse input because
of ``motion_supported_width_spike``.  This postprocessor makes extremum support
and artifact contamination explicit at cycle level.

Definitions (all thresholds are module constants, see below)
------------------------------------------------------------
* Nearest-row diagnostics: for each fitted extremum (``t_systolic_s`` /
  ``t_diastolic_s``) the temporally nearest analysed row of the same video is
  located (min |seconds - t_extremum|) and its raw diagnostics are copied:
  ``surface_weighted_width_px`` (raw width), ``pulse_fit_width_px`` (the
  per-row fitted width the cycle extrema were actually taken from),
  ``evidence_fraction``, ``n_q_nonfallback``, ``detected``, ``quality_flag``,
  ``qc_valid_pulse_input``, ``qc_pulse_exclusion_reason`` and the signed time
  offset ``t_extremum - seconds``.

* Local support window: rows within +/- ``WIN_FRAC * duration_s`` of the
  extremum time, clipped to [``WIN_MIN_S``, ``WIN_MAX_S``] seconds.  Default
  15 % of the cycle duration (bounded 0.08-0.60 s) - small enough to be local
  to the extremum, large enough to contain several analysed rows at the
  tracking stride (~20 fps).  For each window we report, over ALL rows and
  over the pulse-input subset (``qc_valid_pulse_input``):
  counts, fraction of pulse-input rows with ``evidence_fraction > 0`` and
  ``n_q_nonfallback > 0``, median/max ``evidence_fraction``, count of
  strict-valid rows (``qc_valid_primary``), and median / 10th / 90th
  percentile of the raw width.

* Artifact contamination (per cycle, rows with ``t_start_s <= seconds <
  t_end_s``): counts and fractions of hard-excluded rows
  (``qc_valid_pulse_input == False``), ``motion_supported_width_spike == 1``
  rows, and zero-evidence rows (``evidence_fraction <= 0`` or
  ``n_q_nonfallback <= 0`` or non-finite width).

* Pulse SNR: ``pulse_amplitude_px / resid_mad_px`` (amplitude over robust
  residual scatter of the per-row pulse fit).

* Flags (transparent boolean columns, all documented):
  - ``low_snr``: pulse SNR < ``SNR_MIN`` (3.0) or non-finite.
  - ``systole_sparse_direct_evidence`` / ``diastole_sparse_direct_evidence``:
    the nearest row has ``evidence_fraction <= 0`` OR the fraction of
    pulse-input rows with direct evidence in the local window is
    < ``EVID_FRAC_MIN`` (0.5) OR the window contains no pulse-input rows.
  - ``artifact_contaminated``: fraction of hard-excluded rows in the cycle
    > ``EXCLUDED_FRAC_MAX`` (0.2) OR >= 1 motion-supported width spike row.
  - ``edge_or_partial``: ``partial_cycle`` is True (first/last/analysis-end
    cycle of a video).
  - ``low_fit_coverage``: ``fit_row_coverage`` < 0.6 or
    ``fit_span_coverage`` < 0.5 or ``n_fit_valid`` < 5.

* ``qc_systolic_width_use_tier`` - primary-use suggestion for the systolic /
  maximum-width output (systole is the maximum of the fitted pulse).  This
  tier is about whether the WIDTH VALUE is trustworthy, so it deliberately
  does NOT use pulse SNR: a non-pulsing vessel (e.g. nitroglycerin) has low
  amplitude SNR yet the measured width/baseline can still be excellent.
  Conditions considered: ``systole_sparse_direct_evidence``,
  ``artifact_contaminated``, ``low_fit_coverage``, ``edge_or_partial``.
    - ``low_confidence``: systolic width is NaN, ``bad_cycle`` is True, or
      >= 2 of the conditions hold, or
      systole_sparse_direct_evidence AND artifact_contaminated both hold.
    - ``review``: exactly one condition holds, or
      diastole_sparse_direct_evidence holds alone.
    - ``good``: none of the above.

* ``qc_diastolic_width_use_tier`` - same scheme as the systolic width tier
  but centred on ``diastole_sparse_direct_evidence`` (systole and diastole
  evidence support can differ, so they get separate tiers).  Also ignores
  low SNR.  Conditions: dia_sparse, artifact_contaminated, low_fit_coverage,
  edge_or_partial; ``review`` also when systole_sparse holds alone.

* ``qc_pulse_amplitude_use_tier`` - separate suggestion for interpreting the
  pulse AMPLITUDE / waveform shape (``pulse_amplitude_px`` and anything
  derived from pulse timing/shape).  Here low SNR IS central:
  conditions are ``low_snr``, ``artifact_contaminated``,
  ``low_fit_coverage``, ``edge_or_partial``.
    - ``low_confidence``: amplitude is NaN, ``bad_cycle`` is True, or
      >= 2 conditions hold, or low_snr AND artifact_contaminated.
    - ``review``: exactly one condition holds.
    - ``good``: none.
  The tiers are suggestions only - no data are deleted or altered.

Outputs (under ``--output-dir``, default ``.../pulse_analysis/cycle_qc/``):
  * ``wall_echo_axis_fullvideo_pulse_cycles_qc.csv`` - all original cycle
    columns plus the QC columns described above.
  * ``cycle_qc_video_summary.csv`` - per-video flag counts and amplitude/SNR
    distribution summaries.
  * ``cycle_qc_video_summary.json`` - same summary in JSON.
  * ``fig_cycle_qc_<video>.png`` - per-video overview: fitted systolic
    (maximum) width, diastolic (minimum) width, cycle baseline (median of the
    per-row ``pulse_baseline_width_px`` over cycle rows), coloured/marked by
    ``qc_systolic_width_use_tier`` / ``qc_diastolic_width_use_tier`` /
    ``qc_pulse_amplitude_use_tier`` and flag state.
  * ``cycle_qc_metadata.json`` - exact definitions, thresholds, column list.

Run (WSL):
    python \\
        modern_prototype/postprocess_pulse_cycle_qc.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # modern_prototype/
REPO = HERE.parent                               # UltrasoundAudit/

DEFAULT_ROWS = (REPO / "modern_prototype/results/wall_echo_axis_fullvideo/"
                "pulse_analysis/wall_echo_axis_fullvideo_pulse_rows.csv.gz")
DEFAULT_CYCLES = (REPO / "modern_prototype/results/wall_echo_axis_fullvideo/"
                  "pulse_analysis/wall_echo_axis_fullvideo_pulse_cycles.csv")
DEFAULT_OUT = (REPO / "modern_prototype/results/wall_echo_axis_fullvideo/"
               "pulse_analysis/cycle_qc")

RAW_WIDTH_COL = "surface_weighted_width_px"
FIT_WIDTH_COL = "pulse_fit_width_px"
BASELINE_COL = "pulse_baseline_width_px"

# ---- tunable thresholds (documented in metadata) --------------------------
WIN_FRAC = 0.15          # half-window = WIN_FRAC * cycle duration (s)
WIN_MIN_S = 0.08         # lower clip for the half-window (s)
WIN_MAX_S = 0.60         # upper clip for the half-window (s)
EVID_FRAC_MIN = 0.5      # min fraction of pulse-input rows w/ evidence>0
SNR_MIN = 3.0            # amplitude / resid_mad below this -> low_snr
EXCLUDED_FRAC_MAX = 0.2  # hard-excluded fraction above this -> contaminated
FIT_ROW_COV_MIN = 0.6
FIT_SPAN_COV_MIN = 0.5
FIT_N_MIN = 5

TIER_COLORS = {"good": "tab:green", "review": "tab:orange",
               "low_confidence": "tab:red"}


def slugify(video):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", video)


def win_half_s(duration_s):
    return float(np.clip(WIN_FRAC * duration_s, WIN_MIN_S, WIN_MAX_S))


def nearest_row(t_ext, t_arr, pos):
    """Index (position in sorted arrays) of row nearest to t_ext."""
    if not np.isfinite(t_ext):
        return -1
    i = int(np.argmin(np.abs(t_arr - t_ext)))
    return i


def local_window_stats(rows_win):
    """Stats dict for rows inside one extremum window."""
    w = rows_win
    out = {"n_rows": int(len(w))}
    if len(w) == 0:
        out.update({k: np.nan for k in (
            "n_pulse_input", "frac_pulse_evid_pos", "med_evid_pulse",
            "max_evid_pulse", "n_strict_valid", "n_wall_strict_valid",
            "frac_pulse_wall_strict", "med_raw_width_pulse",
            "q10_raw_width_pulse", "q90_raw_width_pulse")})
        out["frac_pulse_evid_pos"] = np.nan
        out["n_pulse_input"] = 0
        return out

    pulse = w[w["qc_valid_pulse_input"].astype(bool)]
    out["n_pulse_input"] = int(len(pulse))
    if len(pulse):
        ev = pulse["evidence_fraction"].to_numpy(float)
        nf = pulse["n_q_nonfallback"].to_numpy(float)
        evid_pos = (ev > 0) & (nf > 0)
        out["frac_pulse_evid_pos"] = float(np.mean(evid_pos))
        evf = ev[np.isfinite(ev)]
        out["med_evid_pulse"] = float(np.median(evf)) if len(evf) else np.nan
        out["max_evid_pulse"] = float(np.max(evf)) if len(evf) else np.nan
        out["n_strict_valid"] = int(pulse["qc_valid_primary"].astype(bool).sum())
        if "qc_valid_wall_strict" in pulse.columns:
            wall_strict = pulse["qc_valid_wall_strict"].astype(bool)
            out["n_wall_strict_valid"] = int(wall_strict.sum())
            out["frac_pulse_wall_strict"] = float(wall_strict.mean())
        else:
            out["n_wall_strict_valid"] = 0
            out["frac_pulse_wall_strict"] = np.nan
        rw = pulse[RAW_WIDTH_COL].to_numpy(float)
        rwf = rw[np.isfinite(rw)]
        if len(rwf):
            out["med_raw_width_pulse"] = float(np.median(rwf))
            out["q10_raw_width_pulse"] = float(np.quantile(rwf, 0.10))
            out["q90_raw_width_pulse"] = float(np.quantile(rwf, 0.90))
        else:
            out["med_raw_width_pulse"] = np.nan
            out["q10_raw_width_pulse"] = np.nan
            out["q90_raw_width_pulse"] = np.nan
    else:
        for k in ("frac_pulse_evid_pos", "med_evid_pulse", "max_evid_pulse",
                  "n_strict_valid", "n_wall_strict_valid",
                  "frac_pulse_wall_strict", "med_raw_width_pulse",
                  "q10_raw_width_pulse", "q90_raw_width_pulse"):
            out[k] = np.nan if k not in {"n_strict_valid", "n_wall_strict_valid"} else 0
        out["n_strict_valid"] = 0
        out["n_wall_strict_valid"] = 0
    return out


def nearest_cols(prefix, i, t_ext, t_arr, df_sorted):
    """Nearest-row diagnostic columns for one extremum."""
    if i < 0:
        return {f"qc_{prefix}_near_dt_s": np.nan,
                f"qc_{prefix}_near_raw_width_px": np.nan,
                f"qc_{prefix}_near_pulse_fit_width_px": np.nan,
                f"qc_{prefix}_near_evidence_fraction": np.nan,
                f"qc_{prefix}_near_n_q_nonfallback": np.nan,
                f"qc_{prefix}_near_near_direct_fraction": np.nan,
                f"qc_{prefix}_near_far_direct_fraction": np.nan,
                f"qc_{prefix}_near_min_wall_direct_fraction": np.nan,
                f"qc_{prefix}_near_qc_valid_wall_strict": np.nan,
                f"qc_{prefix}_near_detected": np.nan,
                f"qc_{prefix}_near_quality_flag": "",
                f"qc_{prefix}_near_qc_valid_pulse_input": np.nan,
                f"qc_{prefix}_near_qc_pulse_exclusion_reason": ""}
    row = df_sorted.iloc[i]
    return {
        f"qc_{prefix}_near_dt_s": float(t_ext - t_arr[i]),
        f"qc_{prefix}_near_raw_width_px": float(row[RAW_WIDTH_COL])
        if pd.notna(row[RAW_WIDTH_COL]) else np.nan,
        f"qc_{prefix}_near_pulse_fit_width_px": float(row[FIT_WIDTH_COL])
        if pd.notna(row.get(FIT_WIDTH_COL, np.nan)) else np.nan,
        f"qc_{prefix}_near_evidence_fraction": float(row["evidence_fraction"])
        if pd.notna(row["evidence_fraction"]) else np.nan,
        f"qc_{prefix}_near_n_q_nonfallback": float(row["n_q_nonfallback"])
        if pd.notna(row["n_q_nonfallback"]) else np.nan,
        f"qc_{prefix}_near_near_direct_fraction":
            float(row["near_direct_fraction"])
            if "near_direct_fraction" in row.index
            and pd.notna(row["near_direct_fraction"]) else np.nan,
        f"qc_{prefix}_near_far_direct_fraction":
            float(row["far_direct_fraction"])
            if "far_direct_fraction" in row.index
            and pd.notna(row["far_direct_fraction"]) else np.nan,
        f"qc_{prefix}_near_min_wall_direct_fraction":
            float(row["min_wall_direct_fraction"])
            if "min_wall_direct_fraction" in row.index
            and pd.notna(row["min_wall_direct_fraction"]) else np.nan,
        f"qc_{prefix}_near_qc_valid_wall_strict":
            bool(row["qc_valid_wall_strict"])
            if "qc_valid_wall_strict" in row.index
            and pd.notna(row["qc_valid_wall_strict"]) else np.nan,
        f"qc_{prefix}_near_detected": bool(row["detected"]),
        f"qc_{prefix}_near_quality_flag": str(row["quality_flag"]),
        f"qc_{prefix}_near_qc_valid_pulse_input":
            bool(row["qc_valid_pulse_input"]),
        f"qc_{prefix}_near_qc_pulse_exclusion_reason":
            str(row["qc_pulse_exclusion_reason"])
            if pd.notna(row["qc_pulse_exclusion_reason"]) else "",
    }


def extremum_block(prefix, t_ext, duration_s, t_arr, df_sorted, t_col):
    """All QC columns for one extremum (nearest-row + local window)."""
    cols = {}
    i = nearest_row(t_ext, t_arr, None)
    cols.update(nearest_cols(prefix, i, t_ext, t_arr, df_sorted))

    if not np.isfinite(t_ext):
        cols[f"qc_{prefix}_win_half_s"] = np.nan
        st = local_window_stats(df_sorted.iloc[0:0])
    else:
        hw = win_half_s(duration_s)
        cols[f"qc_{prefix}_win_half_s"] = hw
        m = np.abs(t_arr - t_ext) <= hw
        st = local_window_stats(df_sorted.iloc[np.nonzero(m)[0]])
    for k, v in st.items():
        cols[f"qc_{prefix}_win_{k}"] = v
    return cols


def qc_cycles(cycles, rows):
    qc_rows = []
    for video, csub in cycles.groupby("video", sort=False):
        rsub = rows[rows["video"] == video].sort_values("seconds")
        t_arr = rsub["seconds"].to_numpy(float)

        for _, cyc in csub.iterrows():
            rec = dict(cyc)
            dur = float(cyc["duration_s"]) if np.isfinite(cyc["duration_s"]) \
                else np.nan
            t_start, t_end = float(cyc["t_start_s"]), float(cyc["t_end_s"])

            # ---- nearest-row + local-window diagnostics -----------------
            rec.update(extremum_block(
                "sys", float(cyc["t_systolic_s"]), dur, t_arr, rsub, "seconds"))
            rec.update(extremum_block(
                "dia", float(cyc["t_diastolic_s"]), dur, t_arr, rsub, "seconds"))

            # ---- artifact contamination within the cycle -----------------
            cm = (t_arr >= t_start) & (t_arr < t_end)
            cw = rsub.iloc[np.nonzero(cm)[0]]
            n_cyc = len(cw)
            rec["qc_cycle_n_rows_in_window"] = int(n_cyc)
            if n_cyc:
                not_pulse = ~cw["qc_valid_pulse_input"].astype(bool)
                spike = cw["qc_motion_supported_width_spike"].fillna(0) \
                    .astype(int) == 1
                ev = cw["evidence_fraction"].to_numpy(float)
                nf = cw["n_q_nonfallback"].to_numpy(float)
                rw = cw[RAW_WIDTH_COL].to_numpy(float)
                zero_ev = ((ev <= 0) | (nf <= 0) | ~np.isfinite(rw))
                rec["qc_cycle_n_hard_excluded"] = int(not_pulse.sum())
                rec["qc_cycle_frac_hard_excluded"] = float(not_pulse.mean())
                rec["qc_cycle_n_motion_spike"] = int(spike.sum())
                rec["qc_cycle_frac_motion_spike"] = float(spike.mean())
                rec["qc_cycle_n_zero_evidence"] = int(zero_ev.sum())
                rec["qc_cycle_frac_zero_evidence"] = float(zero_ev.mean())
                base = cw[BASELINE_COL].to_numpy(float)
                base = base[np.isfinite(base)]
                rec["qc_cycle_baseline_px"] = float(np.median(base)) \
                    if len(base) else np.nan
            else:
                rec["qc_cycle_n_hard_excluded"] = 0
                rec["qc_cycle_frac_hard_excluded"] = np.nan
                rec["qc_cycle_n_motion_spike"] = 0
                rec["qc_cycle_frac_motion_spike"] = np.nan
                rec["qc_cycle_n_zero_evidence"] = 0
                rec["qc_cycle_frac_zero_evidence"] = np.nan
                rec["qc_cycle_baseline_px"] = np.nan

            # ---- pulse SNR ------------------------------------------------
            amp = float(cyc["pulse_amplitude_px"]) \
                if np.isfinite(cyc["pulse_amplitude_px"]) else np.nan
            mad = float(cyc["resid_mad_px"]) \
                if np.isfinite(cyc["resid_mad_px"]) else np.nan
            rec["qc_pulse_snr"] = amp / mad if (np.isfinite(amp)
                                              and np.isfinite(mad)
                                              and mad > 0) else np.nan

            # ---- flags -----------------------------------------------------
            sys_sparse = (
                (rec["qc_sys_near_evidence_fraction"] <= 0)
                or (rec["qc_sys_win_n_pulse_input"] == 0)
                or (rec["qc_sys_win_frac_pulse_evid_pos"] < EVID_FRAC_MIN))
            dia_sparse = (
                (rec["qc_dia_near_evidence_fraction"] <= 0)
                or (rec["qc_dia_win_n_pulse_input"] == 0)
                or (rec["qc_dia_win_frac_pulse_evid_pos"] < EVID_FRAC_MIN))
            contaminated = (
                (rec["qc_cycle_frac_hard_excluded"] > EXCLUDED_FRAC_MAX)
                or (rec["qc_cycle_n_motion_spike"] >= 1))
            edge = bool(cyc["partial_cycle"])
            low_cov = (float(cyc["fit_row_coverage"]) < FIT_ROW_COV_MIN
                       or float(cyc["fit_span_coverage"]) < FIT_SPAN_COV_MIN
                       or int(cyc["n_fit_valid"]) < FIT_N_MIN)
            snr = rec["qc_pulse_snr"]
            low_snr = (not np.isfinite(snr)) or (snr < SNR_MIN)

            rec["qc_low_snr"] = bool(low_snr)
            rec["qc_systole_sparse_direct_evidence"] = bool(sys_sparse)
            rec["qc_diastole_sparse_direct_evidence"] = bool(dia_sparse)
            rec["qc_artifact_contaminated"] = bool(contaminated)
            rec["qc_edge_or_partial"] = edge
            rec["qc_low_fit_coverage"] = bool(low_cov)

            # ---- primary-use tiers --------------------------------------
            # Width tier: evidence/artifact/coverage/edge only - NOT SNR,
            # because a non-pulsing vessel can still have excellent width.
            w_conds = [sys_sparse, contaminated, low_cov, edge]
            bad = bool(cyc["bad_cycle"])
            w_sys_nan = not np.isfinite(float(cyc["width_systolic_px"]))
            n_w = sum(w_conds)
            if (w_sys_nan or bad or n_w >= 2
                    or (sys_sparse and contaminated)):
                width_tier = "low_confidence"
            elif n_w == 1 or dia_sparse:
                width_tier = "review"
            else:
                width_tier = "good"
            rec["qc_systolic_width_use_tier"] = width_tier

            # Diastolic width tier: mirror of systolic, dia-sparse centred.
            d_conds = [dia_sparse, contaminated, low_cov, edge]
            w_dia_nan = not np.isfinite(float(cyc["width_diastolic_px"]))
            n_d = sum(d_conds)
            if (w_dia_nan or bad or n_d >= 2
                    or (dia_sparse and contaminated)):
                dia_tier = "low_confidence"
            elif n_d == 1 or sys_sparse:
                dia_tier = "review"
            else:
                dia_tier = "good"
            rec["qc_diastolic_width_use_tier"] = dia_tier

            # Waveform/amplitude tier: low SNR is central here.
            a_conds = [low_snr, contaminated, low_cov, edge]
            n_a = sum(a_conds)
            if (not np.isfinite(amp) or bad or n_a >= 2
                    or (low_snr and contaminated)):
                amp_tier = "low_confidence"
            elif n_a == 1:
                amp_tier = "review"
            else:
                amp_tier = "good"
            rec["qc_pulse_amplitude_use_tier"] = amp_tier

            qc_rows.append(rec)
    return pd.DataFrame(qc_rows)


def video_summary(qc):
    rows = []
    for video, sub in qc.groupby("video", sort=False):
        r = {"video": video, "n_cycles": int(len(sub))}
        for f in ("qc_low_snr", "qc_systole_sparse_direct_evidence",
                  "qc_diastole_sparse_direct_evidence", "qc_artifact_contaminated",
                  "qc_edge_or_partial", "qc_low_fit_coverage"):
            r[f + "_n"] = int(sub[f].sum())
            r[f + "_frac"] = float(sub[f].mean())
        for tcol in ("qc_systolic_width_use_tier", "qc_diastolic_width_use_tier",
                     "qc_pulse_amplitude_use_tier"):
            r[tcol + "_good_n"] = int((sub[tcol] == "good").sum())
            r[tcol + "_review_n"] = int((sub[tcol] == "review").sum())
            r[tcol + "_low_confidence_n"] = int(
                (sub[tcol] == "low_confidence").sum())
        for col, tag in (("pulse_amplitude_px", "amp"), ("qc_pulse_snr", "snr")):
            v = sub[col].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v):
                r[f"{tag}_median"] = float(np.median(v))
                r[f"{tag}_p10"] = float(np.quantile(v, 0.10))
                r[f"{tag}_p90"] = float(np.quantile(v, 0.90))
                r[f"{tag}_min"] = float(np.min(v))
                r[f"{tag}_max"] = float(np.max(v))
            else:
                r[f"{tag}_median"] = r[f"{tag}_p10"] = r[f"{tag}_p90"] = np.nan
                r[f"{tag}_min"] = r[f"{tag}_max"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def fig_video(video, csub, out_path):
    c = csub.sort_values("t_start_s")
    tmid = 0.5 * (c["t_start_s"] + c["t_end_s"])
    tier = c["qc_systolic_width_use_tier"].astype(str)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    ax = axes[0]
    for tv, col in TIER_COLORS.items():
        m = (tier == tv).to_numpy()
        ax.scatter(tmid[m], c.loc[m, "width_systolic_px"], s=10, c=col,
                   alpha=0.55, label=f"systolic width tier={tv}", zorder=3)
    base = c["qc_cycle_baseline_px"].to_numpy(float)
    ax.plot(tmid, base, color="k", lw=0.7, alpha=0.5,
            label="cycle baseline (median pulse_baseline)")
    ax.set_ylabel("width (px)")
    ax.set_title(f"{video} - fitted systolic (max) width by WIDTH-use tier\n"
                 "(width tier ignores pulse SNR: non-pulsing vessels can still "
                 "have good width/baseline)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")

    ax = axes[1]
    dtier = c["qc_diastolic_width_use_tier"].astype(str)
    for tv, col in TIER_COLORS.items():
        m = (dtier == tv).to_numpy()
        ax.scatter(tmid[m], c.loc[m, "width_diastolic_px"], s=10, c=col,
                   alpha=0.55, label=f"diastolic width tier={tv}")
    ax.set_ylabel("width (px)")
    ax.set_title("fitted diastolic (min) width - colour = DIASTOLIC width-use "
                 "tier (separate from systolic: evidence support can differ)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")

    ax = axes[2]
    snr = c["qc_pulse_snr"].to_numpy(float)
    atier = c["qc_pulse_amplitude_use_tier"].astype(str)
    for tv, col in TIER_COLORS.items():
        m = (atier == tv).to_numpy()
        ax.scatter(tmid[m], snr[m], s=10, c=col, alpha=0.55,
                   label=f"amplitude tier={tv}")
    ax.axhline(SNR_MIN, color="r", lw=0.8, ls="--", label=f"SNR={SNR_MIN}")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylabel("pulse SNR (amp/resid MAD)")
    ax.set_xlabel("time (s)")
    ax.set_title("pulse SNR - colour = pulse-AMPLITUDE/waveform use tier "
                 "(low SNR counts here, not in the width tier)")
    ax.legend(fontsize=7, ncol=4, loc="upper right")

    # mark contaminated / sparse cycles on top panel via marker edge
    for tv, col in TIER_COLORS.items():
        m = ((tier == tv)
             & (c["qc_artifact_contaminated"] | c["qc_systole_sparse_direct_evidence"]
                | c["qc_low_snr"])).to_numpy()
        ax.scatter(tmid[m], c.loc[m, "width_systolic_px"], s=14, facecolors="none",
                   edgecolors="k", linewidths=0.5, zorder=4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    ap.add_argument("--cycles", type=Path, default=DEFAULT_CYCLES)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.rows, low_memory=False)
    cycles = pd.read_csv(args.cycles, low_memory=False)
    print(f"rows: {len(rows)}  cycles: {len(cycles)}")

    qc = qc_cycles(cycles, rows)
    out_csv = args.output_dir / "wall_echo_axis_fullvideo_pulse_cycles_qc.csv"
    qc.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(qc)} cycles, {qc.shape[1]} cols)")

    summary = video_summary(qc)
    summ_csv = args.output_dir / "cycle_qc_video_summary.csv"
    summary.to_csv(summ_csv, index=False)
    summ_json = args.output_dir / "cycle_qc_video_summary.json"
    summ_json.write_text(json.dumps(summary.to_dict(orient="records"),
                                    indent=2, default=str))
    print(f"wrote {summ_csv} / {summ_json}")

    for video, csub in qc.groupby("video", sort=False):
        fig_path = args.output_dir / f"fig_cycle_qc_{slugify(video)}.png"
        fig_video(video, csub, fig_path)
        print(f"wrote {fig_path}")

    meta = {
        "description": "Cycle-level QC postprocessor for full-video pulse "
                       "analysis (diagnostic only; fits/measurements unchanged).",
        "inputs": {"rows": str(args.rows), "cycles": str(args.cycles)},
        "thresholds": {
            "win_frac_of_cycle_duration": WIN_FRAC,
            "win_min_s": WIN_MIN_S, "win_max_s": WIN_MAX_S,
            "evidence_frac_min": EVID_FRAC_MIN, "snr_min": SNR_MIN,
            "excluded_frac_max": EXCLUDED_FRAC_MAX,
            "fit_row_coverage_min": FIT_ROW_COV_MIN,
            "fit_span_coverage_min": FIT_SPAN_COV_MIN,
            "fit_n_min": FIT_N_MIN,
        },
        "definitions": {
            "nearest_row": "row of same video minimising |seconds - t_extremum|",
            "local_window": "all analysed rows within +/- clipped "
                            "WIN_FRAC*duration_s of the extremum time",
            "pulse_snr": "pulse_amplitude_px / resid_mad_px",
            "wall_strict_columns": "near/far/min_wall_direct_fraction and "
                          "qc_valid_wall_strict are copied as nearest-row "
                          "diagnostics and counted in local extremum windows "
                          "when present; they do not alter the legacy tiers.",
            "zero_evidence_row": "evidence_fraction<=0 or n_q_nonfallback<=0 "
                                 "or non-finite raw width",
            "hard_excluded": "qc_valid_pulse_input == False",
            "tier_rules": "see module docstring: systolic/diastolic "
                          "width_use_tier use sparse-direct-evidence/"
                          "artifact/coverage/edge/bad/NaN only (NOT low_snr); "
                          "pulse_amplitude_use_tier adds low_snr as a central "
                          "condition",
        },
        "n_cycles": int(len(qc)),
        "videos": sorted(qc["video"].unique().tolist()),
    }
    meta_path = args.output_dir / "cycle_qc_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
