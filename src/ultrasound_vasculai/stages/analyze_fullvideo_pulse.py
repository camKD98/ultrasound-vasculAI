#!/usr/bin/env python3
"""
Prototype pulsatile-analysis pipeline for the three full-video
wall-tracking datasets (Day 1 step protocol, epicatechin, nitroglycerin).

Reads:
  modern_prototype/results/wall_echo_axis_fullvideo/motion_qc/
      wall_echo_axis_fullvideo_motion_qc.csv.gz
  modern_prototype/pump_protocol_prototype.json   (provisional protocols)

Writes (under modern_prototype/results/wall_echo_axis_fullvideo/pulse_analysis/):
  wall_echo_axis_fullvideo_pulse_rows.csv.gz   original columns + pulse columns
  wall_echo_axis_fullvideo_pulse_cycles.csv    one row per pulse cycle per video
  pulse_freq_diagnostic_windows.csv            per-window spectral diagnostics
  pulse_metadata.json                          counts, params, caveats
  fig_pulse_protocol_validation_<video>.png    spectral power vs protocol rpm
  fig_pulse_full_<video>.png                   full-video width + fitted pulse
  fig_pulse_zoom_<video>_<t0>_<t1>s.png        zoomed raw/fit panels

Masks
-----
qc_valid_primary      STRICT diagnostic mask: detected & quality_flag=='ok',
                      excluding motion-supported width spikes and rows at or
                      after each video's protocol analysis_end_s (user-
                      confirmed unusable trailing footage).
                      Kept for QC diagnostics only; it is phase/width biased
                      in Day 1 (wide/systolic rows often have low evidence).
qc_valid_wall_strict  Additional strict endpoint mask: qc_valid_primary plus
                      sufficient direct/non-fallback evidence on EACH wall
                      separately. Intended for final non-flagged width rows;
                      not used as pulse-fit input.
qc_valid_pulse_input  Fit-input mask: finite width, no motion-supported spike,
                      outside each video's analysis_end_s tail, and at least one
                      non-fallback q position (evidence_fraction > 0). Rows are
                      NOT excluded merely for detected==False, low_evidence /
                      high_spatial_mad quality flags, or unsupported width
                      spikes, because those often are real pulsatile/extreme
                      rows. Robust Huber regression rejects unstructured noise.

Method summary
--------------
* Protocol track: rpm(t) piecewise-constant from the JSON; pulse frequency
  Hz = rpm * pulses_per_revolution / 60 (= rpm/15 for 4 pulses/rev).
  Phase = time integral of pulse Hz, in radians.
* Spectral diagnostic: rolling-median detrended pulse-input widths, windowed
  demodulation at integer rpm candidates 5-35 in ~20 s windows.
* Pulse fit: per-row local weighted least squares on PULSE-INPUT rows only,
  model = intercept + linear time + harmonics 1&2 of integrated phase,
  window = +/-3 pulse cycles, Huber reweighting. Coverage/gaps are measured
  on the pulse-input sample series. Stability gating additionally requires
  phase-space coverage (occupied phase bins) so clustered inputs cannot drive
  the fit. Poor fits -> NaN (no invented data).
* A strict-input fit is also computed (pulse_fit_width_strict_px) purely as a
  diagnostic; cycle extraction uses the main pulse-input fit.
* Cycles: boundaries at 2*pi phase crossings; systole/diastole from the
  smooth fitted trace (not raw peaks).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "wall_echo_axis_fullvideo"
QC_CSV = RESULTS_DIR / "motion_qc" / "wall_echo_axis_fullvideo_motion_qc.csv.gz"
PROTOCOL_JSON = ROOT / "pump_protocol_prototype.json"
OUT_DIR = RESULTS_DIR / "pulse_analysis"

WIDTH_COL = "surface_weighted_width_px"
VIDEO_COL = "video"
TIME_COL = "seconds"
TWO_PI = 2.0 * np.pi

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
DEFAULT_PPR = 4                # pulses per revolution (overridden by JSON)
RPM_CANDIDATES = np.arange(5, 36)          # integer rpm candidates 5..35
SPEC_WIN_S = 20.0
SPEC_STEP_S = 10.0
SPEC_MIN_POINTS = 40
SPEC_MIN_SPAN_S = 15.0
DETREND_WINDOW_S = 60.0        # rolling-median window for slow baseline drift

FIT_WINDOW_CYCLES = 3.0        # +/- pulse cycles around each analysed row
FIT_MIN_VALID = 12             # minimum pulse-input points in local window
FIT_MIN_SPAN_CYCLES = 2.5      # input data must span >= this many pulse cycles
FIT_MAX_GAP_CYCLES = 2.0       # largest allowed gap between inputs (incl edges)
FIT_MIN_COVER_FRAC = 0.25      # n_inputs / expected inputs in window
FIT_PHASE_BINS = 12            # unit-circle phase bins for coverage check
FIT_MIN_PHASE_BINS = 8         # require >= this many occupied bins (~67%)
N_ROBUST_ITERS = 2             # Huber reweighting passes after initial WLS
HUBER_C = 1.345

# Additional wall-specific endpoint mask. 0.625 means at least 10/16
# q positions on EACH wall must be direct/non-fallback detections.
WALL_DIRECT_MIN_DEFAULT = 0.625

CYCLE_MIN_FIT_ROWS = 5         # min fit-valid rows to compute cycle amplitude
CYCLE_MIN_FIT_COVERAGE = 0.30
CYCLE_MIN_VALID_ROWS = 3
CYCLE_MIN_FIT_SPAN = 0.5

# Epicatechin video id + fallback analysis end used only when the protocol
# JSON does not specify analysis_end_s for it (historical 270 s tail).
EPI_VIDEO = "Day_2_4.46microm_epctcn_20240814111722"
EPI_ANALYSIS_END_S = 270.0

# Zoom panels required by the task
ZOOMS = {
    "Day_1_7-28rpm_20231128165804": [(20, 50, "7rpm"), (190, 220, "21rpm_a"),
                                    (350, 390, "28rpm")],
    "Day_2_4.46microm_epctcn_20240814111722": [(120, 150, "7rpm")],
    "Day_2_nitroglycerine_20231129173323": [(850, 880, "14rpm_late"),
                                           (360, 378, "artifact")],
}


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------
def load_protocol():
    with open(PROTOCOL_JSON, "r", encoding="utf-8") as fh:
        proto = json.load(fh)
    ppr = float(proto.get("pulses_per_revolution", DEFAULT_PPR))
    return proto, ppr


def rpm_track(segments, t):
    """Piecewise-constant rpm(t); clamps to first/last segment outside."""
    t = np.asarray(t, dtype=float)
    starts = np.array([s["t_start_s"] for s in segments], dtype=float)
    rpms = np.array([s["rpm"] for s in segments], dtype=float)
    idx = np.searchsorted(starts, t, side="right") - 1
    idx = np.clip(idx, 0, len(rpms) - 1)
    return rpms[idx]


def pulse_hz_from_rpm(rpm, ppr):
    return rpm * ppr / 60.0


def analysis_end_for(video, proto, t_fallback_end=np.inf):
    vcfg = proto["videos"].get(video, {})
    end = vcfg.get("analysis_end_s")
    if end is None:
        end = np.inf
    return min(float(end), t_fallback_end)


# ---------------------------------------------------------------------------
# QC masks
# ---------------------------------------------------------------------------
def add_qc_columns(df, proto, min_wall_direct_fraction=WALL_DIRECT_MIN_DEFAULT):
    """Add strict diagnostic, wall-strict endpoint, and pulse-fit masks.

    Does not modify any existing measured columns. ``qc_valid_primary`` keeps
    its historical semantics; ``qc_valid_wall_strict`` is an additional,
    stricter endpoint mask requiring sufficient direct/non-fallback evidence
    on each wall separately.
    """
    n = len(df)
    strict_reason = np.array([""] * n, dtype=object)
    pulse_reason = np.array([""] * n, dtype=object)
    t = df[TIME_COL].astype(float).to_numpy()
    detected = df["detected"].astype(bool).to_numpy()
    qflag = df["quality_flag"].astype(str).to_numpy()
    spike = df["qc_motion_supported_width_spike"].astype(int).to_numpy() == 1
    width = df[WIDTH_COL].to_numpy(float)
    finite_w = np.isfinite(width)
    evidence = df["evidence_fraction"].to_numpy(float)
    nonfallback = df["n_q_nonfallback"].to_numpy(float)
    no_echo = ~((evidence > 0) & (nonfallback > 0))

    # Wall-specific direct-evidence fractions. n_near_fallback/n_far_fallback
    # count fallback positions on each wall separately; n_fallback_q counts
    # transects where either wall is fallback and therefore need not equal
    # their sum. These fractions are diagnostics in their own right and are
    # also used for the stricter endpoint mask below.
    n_q = df["n_q_positions"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        near_direct = 1.0 - df["n_near_fallback"].to_numpy(float) / n_q
        far_direct = 1.0 - df["n_far_fallback"].to_numpy(float) / n_q
    near_direct[~np.isfinite(near_direct)] = np.nan
    far_direct[~np.isfinite(far_direct)] = np.nan
    df["near_direct_fraction"] = near_direct
    df["far_direct_fraction"] = far_direct
    df["min_wall_direct_fraction"] = np.minimum(near_direct, far_direct)
    insufficient_wall_direct = (
        ~np.isfinite(near_direct) | ~np.isfinite(far_direct) |
        (near_direct < min_wall_direct_fraction) |
        (far_direct < min_wall_direct_fraction)
    )
    # Per-video analysis end: rows at/after a video's protocol
    # analysis_end_s are user-confirmed unusable trailing footage. Videos
    # without analysis_end_s get no tail exclusion; the epicatechin video
    # falls back to its historical 270 s value if unspecified.
    videos = df[VIDEO_COL].astype(str).to_numpy()
    end_map = {}
    for v in np.unique(videos):
        end = analysis_end_for(v, proto)
        if v == EPI_VIDEO and not np.isfinite(end):
            end = float(EPI_ANALYSIS_END_S)
        end_map[v] = end
    ends = np.array([end_map[v] for v in videos], dtype=float)
    analysis_tail = t >= ends

    def add(mask, r, arr):
        m = np.asarray(mask, dtype=bool)
        empty = arr == ""
        arr[m & empty] = r
        multi = m & ~empty & (arr != r)
        arr[multi] = arr[multi] + ";" + r

    # strict diagnostic mask (unchanged semantics)
    add(~detected, "not_detected", strict_reason)
    add(qflag != "ok", "quality_flag_not_ok", strict_reason)
    add(spike, "motion_supported_width_spike", strict_reason)
    add(analysis_tail, "user_confirmed_trailing_unusable", strict_reason)
    df["qc_valid_primary"] = (strict_reason == "")
    df["qc_exclusion_reason"] = strict_reason

    # Additional strict endpoint mask. This deliberately leaves
    # qc_valid_primary unchanged for backwards compatibility. It is intended
    # for final/non-flagged width endpoints where a mostly fallback wall is
    # not acceptable even if the overall quality_flag is "ok".
    wall_strict_reason = strict_reason.copy()
    add(insufficient_wall_direct, "insufficient_direct_wall_evidence",
        wall_strict_reason)
    df["qc_valid_wall_strict"] = (wall_strict_reason == "")
    df["qc_wall_strict_exclusion_reason"] = wall_strict_reason

    # pulse-fit input mask: hard exclusions only
    add(~finite_w, "nonfinite_width", pulse_reason)
    add(spike, "motion_supported_width_spike", pulse_reason)
    add(analysis_tail, "user_confirmed_trailing_unusable", pulse_reason)
    add(no_echo, "no_echo_evidence", pulse_reason)
    df["qc_valid_pulse_input"] = (pulse_reason == "")
    df["qc_pulse_exclusion_reason"] = pulse_reason
    return df


# ---------------------------------------------------------------------------
# Spectral diagnostics
# ---------------------------------------------------------------------------
def rolling_median_detrend(y, mask, dt, window_s=DETREND_WINDOW_S):
    """Subtract a centred rolling median (over mask rows) to remove slow drift."""
    ym = y[mask]
    win = int(round(window_s / max(dt, 1e-3)))
    if win % 2 == 0:
        win += 1
    win = max(win, 5)
    s = pd.Series(ym)
    med = s.rolling(win, center=True, min_periods=max(3, win // 3)).median()
    detrended_mask = ym - med.to_numpy()
    out = np.full(len(y), np.nan)
    out[np.nonzero(mask)[0]] = detrended_mask
    return out


def spectral_diagnostics(vname, t, detrended, mask, segments, ppr):
    """Windowed demodulation at integer rpm candidates. Returns list of dicts."""
    rows = []
    tmin, tmax = float(t.min()), float(t.max())

    tm = t[mask]
    dm = detrended[mask]
    okm = np.isfinite(dm)
    tm, dm = tm[okm], dm[okm]
    order = np.argsort(tm)
    tm, dm = tm[order], dm[order]

    start = np.floor(tmin / SPEC_STEP_S) * SPEC_STEP_S
    while start < tmax:
        end = start + SPEC_WIN_S
        m = (tm >= start) & (tm < end)
        n = int(m.sum())
        span = (tm[m].max() - tm[m].min()) if n else 0.0
        if n >= SPEC_MIN_POINTS and span >= SPEC_MIN_SPAN_S:
            tw = tm[m]
            yw = dm[m]
            n = len(tw)
            ymc = yw - yw.mean()
            denom = np.sum(np.abs(ymc))
            if denom > 0:
                center = 0.5 * (start + end)
                proto_rpm = float(rpm_track(segments, np.array([center]))[0])
                best_rpm, best_coh, best_amp = np.nan, -1.0, np.nan
                proto_coh = proto_amp = np.nan
                per_rpm = []
                for rpm in RPM_CANDIDATES:
                    f = rpm * ppr / 60.0
                    dem = np.sum(ymc * np.exp(-2j * np.pi * f * tw))
                    amp = 2.0 * abs(dem) / n
                    coh = abs(dem) / denom
                    per_rpm.append((int(rpm), float(f), float(amp), float(coh)))
                    if coh > best_coh:
                        best_coh, best_rpm, best_amp = coh, int(rpm), amp
                    if abs(rpm - proto_rpm) < 0.5:
                        proto_coh, proto_amp = coh, amp
                for (rpm, f, amp, coh) in per_rpm:
                    rows.append({
                        "video": vname,
                        "window_start_s": float(start),
                        "window_end_s": float(end),
                        "window_center_s": float(center),
                        "n_valid": int(n),
                        "rpm_candidate": rpm,
                        "pulse_freq_hz": f,
                        "spectral_amplitude_px": amp,
                        "spectral_coherence": coh,
                        "best_rpm": best_rpm,
                        "best_coherence": float(best_coh),
                        "best_amplitude_px": float(best_amp),
                        "protocol_rpm": proto_rpm,
                        "protocol_coherence": proto_coh,
                        "protocol_amplitude_px": proto_amp,
                    })
        start += SPEC_STEP_S
    return rows


# ---------------------------------------------------------------------------
# Local harmonic pulse fit
# ---------------------------------------------------------------------------
def fit_pulses_for_video(t, y, phase, pulse_hz, sample_mask,
                         compute_residual=True):
    """Per-row local WLS harmonic fit using sample_mask rows as inputs.

    The fit is evaluated at EVERY row i, but only sample_mask rows inside the
    local +/-FIT_WINDOW_CYCLES window contribute. Coverage/gaps are measured on
    the sample series itself (hard-excluded rows are simply absent).

    Model per row i: intercept + linear-in-time + cos/sin of phase harmonics
    1&2, where phase is the integrated protocol phase (radians).

    Returns dict of arrays aligned with t.
    """
    n = len(t)
    fit_w = np.full(n, np.nan)
    base_w = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    nval = np.zeros(n, dtype=int)
    vfrac = np.zeros(n, dtype=float)
    win_s = np.full(n, np.nan)
    maxgap_s = np.full(n, np.nan)
    phase_bins = np.zeros(n, dtype=int)
    ok = np.zeros(n, dtype=bool)

    sidx = np.nonzero(sample_mask)[0]
    st = t[sidx]
    sy = y[sidx]
    sph = phase[sidx]
    if len(st) < 2:
        return {
            "pulse_fit_width_px": fit_w,
            "pulse_baseline_width_px": base_w,
            "pulse_fit_residual_px": resid,
            "pulse_fit_n_valid": nval,
            "pulse_fit_valid_fraction": vfrac,
            "pulse_fit_window_s": win_s,
            "pulse_fit_max_gap_s": maxgap_s,
            "pulse_fit_phase_bins": phase_bins,
            "pulse_fit_valid": ok.astype(int),
        }
    dt_med = float(np.median(np.diff(st)))

    t_min, t_max = float(t[0]), float(t[-1])
    bin_edges = np.linspace(0.0, TWO_PI, FIT_PHASE_BINS + 1)

    for i in range(n):
        hz = pulse_hz[i]
        if not np.isfinite(hz) or hz <= 0:
            continue
        period = 1.0 / hz
        half = FIT_WINDOW_CYCLES * period
        lo = int(np.searchsorted(st, t[i] - half, side="left"))
        hi = int(np.searchsorted(st, t[i] + half, side="right"))
        nv = hi - lo
        nval[i] = nv
        wlo = max(t[i] - half, t_min)
        whi = min(t[i] + half, t_max)
        win_s[i] = 2.0 * half
        if nv < FIT_MIN_VALID:
            continue

        tt = st[lo:hi]
        yy = sy[lo:hi]
        ph = sph[lo:hi]

        # expected number of sample rows in the clipped window
        expected = (whi - wlo) / max(dt_med, 1e-6)
        vfrac[i] = nv / expected if expected > 0 else 0.0

        # gap checks on the sample series (edges included)
        gaps = np.diff(tt)
        mg = max(float(tt[0] - wlo), float(whi - tt[-1]),
                 float(gaps.max()) if len(gaps) else 0.0)
        span = float(tt[-1] - tt[0])
        maxgap_s[i] = mg

        # phase-space coverage: occupied bins of phase mod 2*pi
        pb = np.floor((ph % TWO_PI) / (TWO_PI / FIT_PHASE_BINS)).astype(int)
        pb = np.clip(pb, 0, FIT_PHASE_BINS - 1)
        n_bins = int(len(np.unique(pb)))
        phase_bins[i] = n_bins

        if (span < FIT_MIN_SPAN_CYCLES * period or
                mg > FIT_MAX_GAP_CYCLES * period or
                vfrac[i] < FIT_MIN_COVER_FRAC or
                n_bins < FIT_MIN_PHASE_BINS):
            continue

        u = (tt - t[i]) / half
        X = np.column_stack([
            np.ones(nv), u,
            np.cos(ph), np.sin(ph),
            np.cos(2.0 * ph), np.sin(2.0 * ph),
        ])

        # initial WLS (uniform weights), then Huber reweighting
        w = np.ones(nv)
        sw = np.ones(nv)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)
        for _ in range(N_ROBUST_ITERS):
            r = yy - X @ beta
            s = 1.4826 * np.median(np.abs(r - np.median(r)))
            if not np.isfinite(s) or s <= 1e-9:
                break
            c = HUBER_C * s
            w = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-12))
            sw = np.sqrt(w)
            beta, *_ = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)

        phi_i = phase[i] % TWO_PI
        xi = np.array([1.0, 0.0,
                       np.cos(phi_i), np.sin(phi_i),
                       np.cos(2.0 * phi_i), np.sin(2.0 * phi_i)])
        fit_w[i] = float(xi @ beta)
        base_w[i] = float(beta[0])   # u=0 at t_i -> intercept + linear term
        if compute_residual and sample_mask[i]:
            resid[i] = y[i] - fit_w[i]
        ok[i] = True

    return {
        "pulse_fit_width_px": fit_w,
        "pulse_baseline_width_px": base_w,
        "pulse_fit_residual_px": resid,
        "pulse_fit_n_valid": nval,
        "pulse_fit_valid_fraction": vfrac,
        "pulse_fit_window_s": win_s,
        "pulse_fit_max_gap_s": maxgap_s,
        "pulse_fit_phase_bins": phase_bins,
        "pulse_fit_valid": ok.astype(int),
    }


# ---------------------------------------------------------------------------
# Cycle extraction
# ---------------------------------------------------------------------------
def extract_cycles(vname, t, strict_valid, pulse_input, fit_w, fit_ok,
                   resid, rpm_arr, phase, analysis_end):
    rows = []
    cyc = np.floor(phase / TWO_PI).astype(int)
    k0, k1 = int(cyc.min()), int(cyc.max())

    for k in range(k0, k1 + 1):
        ph_lo, ph_hi = TWO_PI * k, TWO_PI * (k + 1)
        if ph_lo > phase[-1]:
            break
        t_start = float(np.interp(ph_lo, phase, t)) if ph_lo >= phase[0] else t[0]
        if t_start >= analysis_end:
            break
        t_end = (float(np.interp(ph_hi, phase, t))
                 if ph_hi <= phase[-1] else float(t[-1]))
        t_end = min(t_end, analysis_end)
        if t_end <= t_start:
            continue
        m = cyc == k
        n_rows = int(m.sum())
        if n_rows == 0:
            continue
        idx = np.nonzero(m)[0]
        tt = t[idx]
        sv = strict_valid[idx]
        pv = pulse_input[idx]
        fo = fit_ok[idx].astype(bool)
        fw = fit_w[idx]
        rr = resid[idx]

        n_strict = int(sv.sum())
        n_pulse = int(pv.sum())
        n_fit = int(fo.sum())
        fit_cov = n_fit / max(n_rows, 1)
        if n_fit >= 2:
            ttf = tt[fo]
            fit_span = float((ttf.max() - ttf.min()) /
                             max(t_end - t_start, 1e-9))
        else:
            fit_span = 0.0
        rpm_mean = float(np.mean(rpm_arr[idx]))

        amp = np.nan
        w_sys = t_sys = w_dia = t_dia = np.nan
        if n_fit >= CYCLE_MIN_FIT_ROWS:
            fwv = fw[fo]
            ttv = tt[fo]
            imax = int(np.nanargmax(fwv))
            imin = int(np.nanargmin(fwv))
            w_sys, t_sys = float(fwv[imax]), float(ttv[imax])
            w_dia, t_dia = float(fwv[imin]), float(ttv[imin])
            amp = w_sys - w_dia

        rvalid = rr[np.isfinite(rr)]
        if len(rvalid) >= 3:
            res_med = float(np.median(rvalid))
            res_mad = float(1.4826 * np.median(np.abs(rvalid - res_med)))
        else:
            res_med = res_mad = np.nan

        partial = (k == k0) or (k == k1) or \
            (np.isfinite(analysis_end) and t_end >= analysis_end - 1e-6)
        bad = (n_fit < CYCLE_MIN_FIT_ROWS or
               fit_cov < CYCLE_MIN_FIT_COVERAGE or
               fit_span < CYCLE_MIN_FIT_SPAN or
               n_pulse < CYCLE_MIN_VALID_ROWS or
               not np.isfinite(amp) or amp <= 0.0)

        rows.append({
            "video": vname,
            "cycle_index": k,
            "t_start_s": t_start,
            "t_end_s": t_end,
            "duration_s": t_end - t_start,
            "rpm_mean": rpm_mean,
            "n_rows": n_rows,
            "n_primary_valid": n_strict,
            "n_pulse_input": n_pulse,
            "pulse_input_fraction": n_pulse / max(n_rows, 1),
            "n_fit_valid": n_fit,
            "fit_row_coverage": fit_cov,
            "fit_span_coverage": fit_span,
            "width_systolic_px": w_sys,
            "t_systolic_s": t_sys,
            "width_diastolic_px": w_dia,
            "t_diastolic_s": t_dia,
            "pulse_amplitude_px": amp,
            "resid_median_px": res_med,
            "resid_mad_px": res_mad,
            "partial_cycle": bool(partial),
            "bad_cycle": bool(bad),
        })
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_protocol_validation(vname, diag_df, proto_step_func, out_path):
    d = diag_df[diag_df["video"] == vname]
    if d.empty:
        return
    rpms = np.sort(d["rpm_candidate"].unique())
    times = np.sort(d["window_center_s"].unique())
    coh = np.full((len(rpms), len(times)), np.nan)
    for i, r in enumerate(rpms):
        sub = d[d["rpm_candidate"] == r].set_index("window_center_s")
        coh[i, :] = sub.reindex(times)["spectral_coherence"].to_numpy()
    with np.errstate(invalid="ignore"):
        cn = coh / np.nanmax(coh, axis=0, keepdims=True)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.imshow(cn, aspect="auto", origin="lower",
              extent=[times[0], times[-1], rpms[0], rpms[-1]],
              cmap="viridis", vmin=0, vmax=1)
    tt = np.linspace(times[0], times[-1], 2000)
    ax.step(tt, proto_step_func(tt), where="post", color="white", lw=1.5,
            label="protocol rpm")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rpm candidate")
    ax.set_title("Spectral coherence (20 s windows, detrended) - " + vname)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_full_video(vname, t, y, strict, pulse_input, fit_w, fit_ok, base_w,
                   proto_step_func, out_path):
    fig, ax = plt.subplots(figsize=(15, 4))
    has_w = np.isfinite(y)
    # strict-valid in blue; pulse-input-but-not-strict in orange (faint)
    m_strict = strict & has_w
    m_pulse_only = pulse_input & ~strict & has_w
    ax.scatter(t[m_strict], y[m_strict], s=1.5, c="tab:blue", alpha=0.6,
               label="strict-valid")
    ax.scatter(t[m_pulse_only], y[m_pulse_only], s=1.5, c="tab:orange",
               alpha=0.35, label="pulse-input only")
    fo = fit_ok.astype(bool)
    if fo.any():
        order = np.argsort(t[fo])
        ax.plot(t[fo][order], fit_w[fo][order], lw=0.9, color="tab:red",
                label="pulse fit")
        ax.plot(t[fo][order], base_w[fo][order], lw=0.9, ls="--",
                color="tab:purple", alpha=0.8, label="baseline")
    ax2 = ax.twinx()
    tt = np.linspace(t.min(), t.max(), 2000)
    ax2.step(tt, proto_step_func(tt), where="post", color="green", lw=1.0,
             alpha=0.7)
    ax2.set_ylabel("protocol rpm", color="green")
    ax2.tick_params(axis="y", labelcolor="green")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("width (px)")
    ax.set_title("Full-video width + pulsatile fit - " + vname)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_zoom(vname, t0, t1, label, t, y, strict, pulse_input, fit_w, fit_ok,
             base_w, out_path):
    m = (t >= t0) & (t <= t1)
    if m.sum() < 5:
        return
    tt, yy = t[m], y[m]
    st, pi = strict[m], pulse_input[m]
    fw, fo, bw = fit_w[m], fit_ok[m].astype(bool), base_w[m]
    has_w = np.isfinite(yy)
    cat_strict = st & has_w
    cat_pulse_only = pi & ~st & has_w
    cat_hard = (~pi) & has_w
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(tt[cat_strict], yy[cat_strict], s=20, c="tab:blue", alpha=0.85,
               label="strict-valid")
    ax.scatter(tt[cat_pulse_only], yy[cat_pulse_only], s=20, c="tab:orange",
               alpha=0.8, label="pulse-input only")
    ax.scatter(tt[cat_hard], yy[cat_hard], s=20, c="tab:red", alpha=0.7,
               label="hard-excluded")
    if fo.any():
        order = np.argsort(tt[fo])
        ax.plot(tt[fo][order], fw[fo][order], lw=1.4, color="tab:red",
                label="pulse fit")
        ax.plot(tt[fo][order], bw[fo][order], lw=1.0, ls="--",
                color="tab:purple", alpha=0.9, label="baseline")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("width (px)")
    ax.set_title(f"{vname} - zoom {t0}-{t1} s ({label})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    global PROTOCOL_JSON, QC_CSV, OUT_DIR
    parser = argparse.ArgumentParser(
        description="Prototype pulsatile-cycle analysis (full-video wall "
                    "tracking). Protocol metadata defaults to "
                    "pump_protocol_prototype.json and can be overridden with "
                    "--protocol-json; the QC input CSV and output directory "
                    "can be overridden with --qc-csv and --output-dir.")
    parser.add_argument(
        "--protocol-json", default=str(PROTOCOL_JSON),
        help="Path to the protocol metadata JSON (default: "
             "modern_prototype/pump_protocol_prototype.json). Use a corrected "
             "copy to revise segment times/rpm, analysis bounds, and "
             "per-video calibration/review fields.")
    parser.add_argument(
        "--qc-csv", default=str(QC_CSV),
        help="Path to the motion-QC input CSV (default: "
             "modern_prototype/results/wall_echo_axis_fullvideo/motion_qc/"
             "wall_echo_axis_fullvideo_motion_qc.csv.gz). .gz files are "
             "detected by extension via pandas.")
    parser.add_argument(
        "--output-dir", default=str(OUT_DIR),
        help="Directory for all outputs (default: "
             "modern_prototype/results/wall_echo_axis_fullvideo/"
             "pulse_analysis). Figures, CSVs, and pulse_metadata.json are "
             "written here; existing contents are not cleaned.")
    parser.add_argument(
        "--videos", default="",
        help="Optional comma-separated video substrings; only matching "
             "videos are analysed. Useful for video-partitioned batch runs.")
    parser.add_argument(
        "--min-wall-direct-fraction", type=float,
        default=WALL_DIRECT_MIN_DEFAULT,
        help="Minimum direct/non-fallback q fraction required on EACH wall "
             "for qc_valid_wall_strict (default: %(default)s; 0.625 = "
             "at least 10/16 direct positions per wall).")
    args = parser.parse_args()
    PROTOCOL_JSON = Path(args.protocol_json)
    QC_CSV = Path(args.qc_csv)
    OUT_DIR = Path(args.output_dir)

    t_start_all = time.time()
    proto, ppr = load_protocol()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {QC_CSV}")
    df = pd.read_csv(QC_CSV)
    if args.videos.strip():
        pats = [p.strip() for p in args.videos.split(",") if p.strip()]
        df = df[df[VIDEO_COL].astype(str).apply(
            lambda v: any(p in v for p in pats))].copy()
        print(f"  video filter matched {len(df)} rows for {len(pats)} patterns")
    print(f"  {len(df)} rows; videos: {sorted(df[VIDEO_COL].unique())}")

    df = add_qc_columns(df, proto, args.min_wall_direct_fraction)
    n_strict_total = int(df["qc_valid_primary"].sum())
    n_wall_strict_total = int(df["qc_valid_wall_strict"].sum())
    n_pulse_total = int(df["qc_valid_pulse_input"].sum())
    print(f"Masks: strict={n_strict_total}  wall_strict={n_wall_strict_total}  "
          f"pulse_input={n_pulse_total} of {len(df)}")

    diag_rows = []
    cycle_rows = []
    per_video_summary = {}

    for vname, g in df.groupby(VIDEO_COL, sort=True):
        print(f"\n=== {vname} ===")
        gs = g.sort_values(TIME_COL)
        orig_idx = gs.index.to_numpy()

        t = gs[TIME_COL].to_numpy(float)
        y = gs[WIDTH_COL].to_numpy(float)
        strict = gs["qc_valid_primary"].to_numpy(bool)
        pulse_input = gs["qc_valid_pulse_input"].to_numpy(bool)

        vcfg = proto["videos"].get(vname)
        if vcfg is None:
            print(f"  WARNING: no protocol entry for {vname}; skipping")
            continue
        segs = vcfg["segments"]
        rpm_arr = rpm_track(segs, t)
        pulse_hz = pulse_hz_from_rpm(rpm_arr, ppr)

        # integrated phase (radians), trapezoidal on uneven sample times
        phase = np.zeros(len(t))
        if len(t) > 1:
            phase[1:] = TWO_PI * np.cumsum(
                0.5 * (pulse_hz[1:] + pulse_hz[:-1]) * np.diff(t))

        aend = analysis_end_for(vname, proto, t_fallback_end=t[-1] + 1e-9)

        # ---- spectral diagnostics on pulse-input rows ----
        dt_med_all = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
        det = rolling_median_detrend(y, pulse_input, dt_med_all)
        dr = spectral_diagnostics(vname, t, det, pulse_input, segs, ppr)
        diag_rows.extend(dr)

        def proto_step(tt, segs=segs):
            return rpm_track(segs, np.asarray(tt, dtype=float))

        # ---- main pulse-input fit ----
        print(f"  fitting {len(t)} rows (pulse-input samples="
              f"{int(pulse_input.sum())}) ...")
        ft0 = time.time()
        fr = fit_pulses_for_video(t, y, phase, pulse_hz, pulse_input,
                                  compute_residual=True)
        # ---- strict diagnostic fit (same gating, strict samples) ----
        strict_finite = strict & np.isfinite(y)
        fr_strict = fit_pulses_for_video(t, y, phase, pulse_hz,
                                         strict_finite, compute_residual=False)
        # hard analysis-end rule: no fits inside unusable trailing segment
        beyond = t >= aend - 1e-9
        for res in (fr, fr_strict):
            for key in ("pulse_fit_width_px", "pulse_baseline_width_px",
                        "pulse_fit_residual_px", "pulse_fit_window_s",
                        "pulse_fit_max_gap_s"):
                res[key][beyond] = np.nan
            res["pulse_fit_n_valid"][beyond] = 0
            res["pulse_fit_valid_fraction"][beyond] = 0.0
            res["pulse_fit_phase_bins"][beyond] = 0
            res["pulse_fit_valid"][beyond] = 0
        print(f"  fits done in {time.time()-ft0:.1f}s; "
              f"main_fit_valid={int(fr['pulse_fit_valid'].sum())} "
              f"strict_fit_valid={int(fr_strict['pulse_fit_valid'].sum())}")

        # write new columns back into df via original index
        for k, arr in fr.items():
            if k == "pulse_fit_valid":
                df.loc[orig_idx, k] = arr.astype(int)
            else:
                df.loc[orig_idx, k] = arr
        df.loc[orig_idx, "pulse_fit_width_strict_px"] = \
            fr_strict["pulse_fit_width_px"]
        df.loc[orig_idx, "pulse_fit_valid_strict"] = \
            fr_strict["pulse_fit_valid"].astype(int)
        df.loc[orig_idx, "protocol_rpm"] = rpm_arr
        df.loc[orig_idx, "pulse_freq_hz"] = pulse_hz

        # ---- cycles (main pulse-input fit) ----
        cyc = extract_cycles(vname, t, strict, pulse_input,
                             fr["pulse_fit_width_px"],
                             fr["pulse_fit_valid"].astype(bool),
                             fr["pulse_fit_residual_px"], rpm_arr,
                             phase, aend)
        cycle_rows.extend(cyc)

        n_strict = int(strict.sum())
        n_pulse = int(pulse_input.sum())
        n_fit = int(fr["pulse_fit_valid"].sum())
        # extreme-fit diagnostic: max |fit - baseline| and fit range
        fo = fr["pulse_fit_valid"].astype(bool)
        dev = np.abs(fr["pulse_fit_width_px"] - fr["pulse_baseline_width_px"])
        per_video_summary[vname] = {
            "n_rows": int(len(t)),
            "t_range_s": [float(t[0]), float(t[-1])],
            "analysis_end_s": float(aend),
            "n_strict_valid": n_strict,
            "n_pulse_input": n_pulse,
            "n_fit_valid": n_fit,
            "n_strict_fit_valid": int(fr_strict["pulse_fit_valid"].sum()),
            "max_abs_fit_minus_baseline_px":
                float(np.nanmax(dev)) if fo.any() else None,
            "n_cycles": len(cyc),
            "n_bad_cycles": int(sum(c["bad_cycle"] for c in cyc)),
            "n_partial_cycles": int(sum(c["partial_cycle"] for c in cyc)),
        }
        print(f"  strict={n_strict} pulse_input={n_pulse} fit={n_fit} "
              f"cycles={len(cyc)}")

        # ---- figures ----
        safe = vname.replace("/", "_")
        fig_protocol_validation(
            vname, pd.DataFrame(diag_rows), proto_step,
            OUT_DIR / f"fig_pulse_protocol_validation_{safe}.png")
        fig_full_video(
            vname, t, y, strict, pulse_input, fr["pulse_fit_width_px"],
            fr["pulse_fit_valid"].astype(bool),
            fr["pulse_baseline_width_px"], proto_step,
            OUT_DIR / f"fig_pulse_full_{safe}.png")
        for (z0, z1, zlab) in ZOOMS.get(vname, []):
            fig_zoom(vname, z0, z1, zlab, t, y, strict, pulse_input,
                     fr["pulse_fit_width_px"],
                     fr["pulse_fit_valid"].astype(bool),
                     fr["pulse_baseline_width_px"],
                     OUT_DIR / f"fig_pulse_zoom_{safe}_{z0}_{z1}s.png")

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    print("\nWriting outputs ...")
    rows_path = OUT_DIR / "wall_echo_axis_fullvideo_pulse_rows.csv.gz"
    df.to_csv(rows_path, index=False, compression="gzip")
    print(f"  wrote {rows_path} ({len(df)} rows)")

    cyc_df = pd.DataFrame(cycle_rows)
    cyc_path = OUT_DIR / "wall_echo_axis_fullvideo_pulse_cycles.csv"
    cyc_df.to_csv(cyc_path, index=False)
    print(f"  wrote {cyc_path} ({len(cyc_df)} cycles)")

    diag_df = pd.DataFrame(diag_rows)
    diag_path = OUT_DIR / "pulse_freq_diagnostic_windows.csv"
    diag_df.to_csv(diag_path, index=False)
    print(f"  wrote {diag_path} ({len(diag_df)} rows)")

    # amplitude summary by video/rpm (non-bad cycles only)
    amp_summary = []
    if len(cyc_df):
        good = cyc_df[(~cyc_df["bad_cycle"]) &
                      np.isfinite(cyc_df["pulse_amplitude_px"])].copy()
        good["rpm_int"] = good["rpm_mean"].round().astype(int)
        for (v, r), grp in good.groupby(["video", "rpm_int"]):
            amp_summary.append({
                "video": v, "rpm": int(r),
                "n_cycles": int(len(grp)),
                "median_amplitude_px": float(grp["pulse_amplitude_px"].median()),
                "median_resid_mad_px": float(grp["resid_mad_px"].median()),
            })

    # protocol validation summary
    valid_summary = []
    if len(diag_df):
        wsum = diag_df.groupby(["video", "window_center_s"]).agg(
            best_rpm=("best_rpm", "first"),
            protocol_rpm=("protocol_rpm", "first"),
            best_coh=("best_coherence", "first"),
            proto_coh=("protocol_coherence", "first"),
        ).reset_index()
        for v, grp in wsum.groupby("video"):
            valid_summary.append({
                "video": v,
                "n_windows": int(len(grp)),
                "frac_best_eq_protocol": float(
                    (grp["best_rpm"] == grp["protocol_rpm"]).mean()),
                "median_best_coherence": float(grp["best_coh"].median()),
                "median_protocol_coherence": float(grp["proto_coh"].median()),
            })

    metadata = {
        "created_utc": pd.Timestamp.now("UTC").isoformat(),
        "runtime_seconds": round(time.time() - t_start_all, 1),
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "qc_csv": str(QC_CSV),
            "protocol_json": str(PROTOCOL_JSON),
        },
        "protocol": proto,
        "params": {
            "pulses_per_revolution": ppr,
            "pulse_frequency_hz": "rpm * ppr / 60 (= rpm/15 for ppr=4)",
            "spec_window_s": SPEC_WIN_S,
            "spec_step_s": SPEC_STEP_S,
            "rpm_candidates": [int(r) for r in RPM_CANDIDATES],
            "detrend_window_s": DETREND_WINDOW_S,
            "fit_window_cycles": FIT_WINDOW_CYCLES,
            "fit_min_valid": FIT_MIN_VALID,
            "fit_min_span_cycles": FIT_MIN_SPAN_CYCLES,
            "fit_max_gap_cycles": FIT_MAX_GAP_CYCLES,
            "fit_min_cover_frac": FIT_MIN_COVER_FRAC,
            "fit_phase_bins": FIT_PHASE_BINS,
            "fit_min_phase_bins": FIT_MIN_PHASE_BINS,
            "n_robust_iters": N_ROBUST_ITERS,
            "huber_c": HUBER_C,
            "min_wall_direct_fraction": float(args.min_wall_direct_fraction),
            "epi_analysis_end_s": EPI_ANALYSIS_END_S,
        },
        "masks": {
            "qc_valid_primary": "STRICT diagnostic only: detected & "
                "quality_flag=='ok', no motion-supported spike, outside each "
                "video's analysis_end_s tail. Phase/width biased in Day 1; "
                "NOT used for fitting.",
            "qc_valid_wall_strict": "Additional strict endpoint mask: "
                "qc_valid_primary plus near/far direct fractions both >= "
                "min_wall_direct_fraction. Intended for final non-flagged "
                "width endpoints; does not alter pulse fitting input.",
            "qc_valid_pulse_input": "Fit-input mask: finite width, no "
                "motion-supported spike, outside each video's analysis_end_s "
                "tail, evidence_fraction>0 and n_q_nonfallback>0. Does NOT "
                "exclude detected==False, low_evidence/high_spatial_mad, or "
                "unsupported width spikes.",
            "n_strict_total": n_strict_total,
            "n_wall_strict_total": n_wall_strict_total,
            "n_pulse_input_total": n_pulse_total,
            "n_rows_total": int(len(df)),
        },
        "per_video": per_video_summary,
        "protocol_validation": valid_summary,
        "amplitude_by_video_rpm": amp_summary,
        "caveats": [
            "Protocols in pump_protocol_prototype.json are PROVISIONAL/INFERRED "
            "and user-reviewable, not ground truth.",
            "qc_valid_primary (strict) is phase/width biased in Day 1: wide/"
            "systolic rows often have low evidence; it is kept only as a "
            "diagnostic and for pulse_fit_width_strict_px.",
            "qc_valid_pulse_input includes low_evidence/high_spatial_mad and "
            "unsupported-spike rows; uniform weights + Huber reweighting are "
            "used (evidence_fraction is phase-biased and is NOT a weight).",
            "Spectral diagnostics now use pulse-input rows (less systole bias) "
            "with 60 s rolling-median detrending; step transitions are smeared.",
            "Fit stability gating: >=12 inputs, >=2.5-cycle span, <=2-cycle max "
            "gap, >=25% coverage of expected pulse-input samples, and >=8/12 "
            "occupied phase bins; failures -> NaN (no invented data).",
            "Videos with protocol videos[video].analysis_end_s have rows "
            ">= that time excluded entirely (user-confirmed unusable "
            "trailing footage); epicatechin falls back to 270 s when "
            "unspecified. No fits are produced in those tails.",
            "Phase origin is arbitrary but consistent within each video "
            "(phase=0 at the first analysed row).",
            "pulse_fit_width_strict_px is a diagnostic only; cycle extraction "
            "uses the main pulse-input fit (pulse_fit_width_px).",
        ],
    }
    meta_path = OUT_DIR / "pulse_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"  wrote {meta_path}")

    print("\n=== Protocol validation ===")
    for s in valid_summary:
        print(f"  {s['video']}: windows={s['n_windows']} "
              f"best==protocol {s['frac_best_eq_protocol']:.2f} "
              f"med best_coh={s['median_best_coherence']:.3f} "
              f"med proto_coh={s['median_protocol_coherence']:.3f}")

    print("\n=== Median pulse amplitude by video/rpm (non-bad cycles) ===")
    if amp_summary:
        for a in amp_summary:
            print(f"  {a['video']} rpm={a['rpm']}: n={a['n_cycles']} "
                  f"median_amp={a['median_amplitude_px']:.2f} px "
                  f"median_resid_mad={a['median_resid_mad_px']:.2f} px")
    else:
        print("  none")

    print(f"\nTotal runtime {time.time()-t_start_all:.1f}s")


if __name__ == "__main__":
    main()
