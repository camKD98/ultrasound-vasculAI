#!/usr/bin/env python
"""Per-video vessel dilation time-series plots from batch pulse analysis.

For each video in ``wall_echo_axis_fullvideo_pulse_rows.csv.gz`` (cross-checked
against the cycle-QC table and the pump protocol JSON) this script writes:

* ``fig_dilation_timeseries_<video>.png`` - two-panel figure:
    - top: raw ``surface_weighted_width_px`` (faint, pulse-input rows only),
      continuous ``pulse_fit_width_px`` (thin translucent red), continuous
      ``pulse_baseline_width_px`` (strong dark), cycle systolic/max widths
      (green) and diastolic/min widths (orange, secondary).  Marker style
      encodes the QC use tier (filled=good, open=review, x/gray=
      low_confidence).  Light red rug ticks at the top mark rows with
      ``qc_motion_supported_width_spike == 1``.
    - bottom: percent change relative to a per-video reference width -
      continuous baseline percent (dark), systolic percent at cycle
      extremum times (green, tier-styled), diastolic percent (orange, faint).
      A secondary right axis shows the protocol rpm(t) step.
* ``batch_dilation_timeseries_overview.png`` - small-multiples contact sheet
  of the percent-change panel for all videos.
* ``batch_dilation_timeseries_index.csv`` - per-video reference width,
  reference window, row/cycle counts, protocol info, output filename.
* ``dilation_timeseries_metadata.json`` - method / inputs / QC semantics /
  caveats.

Widths are primarily PIXEL widths from the wall-echo axis tracker; when the
protocol JSON contains a positive ``scale_calibration.px_per_mm`` the top panel
adds a provisional mm right axis. The percent panel is the scale-invariant
within-video dilation measure.
"""

import argparse
import json
import math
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
DEFAULT_OUT = (REPO_ROOT / "results" / "batch_wall_echo"
               / "dilation_timeseries")

# Reference-width window: median valid pulse baseline over the first
# REF_WINDOW_S seconds, falling back to the first REF_FALLBACK_FRAC of the
# video when the primary window holds too few valid rows.
REF_WINDOW_S = 30.0
REF_FALLBACK_FRAC = 0.20
REF_MIN_ROWS = 10

TIER_GOOD = "good"
TIER_REVIEW = "review"
TIER_LOW = "low_confidence"

# marker style per QC use tier
TIER_STYLE = {
    TIER_GOOD: dict(marker="o", facecolor="auto", edgecolor="k",
                    linewidths=0.3),
    TIER_REVIEW: dict(marker="o", facecolor="none", edgecolor="k",
                      linewidths=0.8),
    TIER_LOW: dict(marker="x", facecolor="gray", edgecolor="gray",
                   linewidths=0.8),
}

RAW_COLOR = "#9ecae1"          # faint raw width
FIT_COLOR = "#fb6a4a"          # translucent red pulse fit
BASE_COLOR = "#1a1a1a"         # strong dark baseline
SYS_COLOR = "#2ca02c"          # green systolic
DIA_COLOR = "#ff7f0e"          # orange diastolic
SPIKE_COLOR = "#d62728"
DPI = 140
MAX_RUG_TICKS = 4000           # subsample motion-spike rug ticks if needed


def _finite(s):
    return np.isfinite(pd.to_numeric(s, errors="coerce").to_numpy(float))


def _tier_scatter(ax, t, w, tier, color, s=14, alpha=0.9, zorder=5):
    """Scatter points with marker style driven by QC tier string array."""
    tier = np.asarray(tier).astype(str)
    t = np.asarray(t, float)
    w = np.asarray(w, float)
    ok = np.isfinite(t) & np.isfinite(w)
    for tv, style in TIER_STYLE.items():
        m = ok & (tier == tv)
        if not m.any():
            continue
        fc = color if tv == TIER_GOOD else "none"
        ec = "k" if tv == TIER_GOOD else ("gray" if tv == TIER_LOW else color)
        mk = "x" if tv == TIER_LOW else "o"
        kw = dict(s=s, marker=mk, alpha=alpha, zorder=zorder,
                  label=f"{tv}")
        if mk == "x":
            kw["color"] = "gray"  # 'x' markers are drawn with the marker color
        else:
            kw["facecolors"] = fc
            kw["edgecolors"] = ec
            kw["linewidths"] = style["linewidths"]
        ax.scatter(t[m], w[m], **kw)
    # any unexpected tier value -> plain gray dots so nothing is dropped
    known = np.isin(tier, list(TIER_STYLE))
    m = ok & ~known
    if m.any():
        ax.scatter(t[m], w[m], s=s, marker="o", facecolors="gray",
                   edgecolors="k", linewidths=0.3, alpha=alpha, zorder=zorder,
                   label="other tier")


def reference_width(rows):
    """Median valid pulse baseline over first REF_WINDOW_S s, else first
    REF_FALLBACK_FRAC of video.  Returns (ref_width, window_end_s, label)."""
    t = rows["seconds"].to_numpy(float)
    base = rows["pulse_baseline_width_px"].to_numpy(float)
    fit_ok = rows["pulse_fit_valid"].fillna(False).astype(bool).to_numpy()
    valid = np.isfinite(t) & np.isfinite(base) & fit_ok
    duration = float(np.nanmax(t)) if len(t) else 0.0

    end_primary = min(REF_WINDOW_S, duration)
    m = valid & (t < end_primary)
    if m.sum() >= REF_MIN_ROWS:
        return float(np.median(base[m])), float(end_primary), \
            f"first {end_primary:.1f} s"

    end_fb = max(REF_FALLBACK_FRAC * duration, end_primary)
    m2 = valid & (t < end_fb)
    if m2.sum() >= REF_MIN_ROWS:
        return float(np.median(base[m2])), float(end_fb), \
            f"first {REF_FALLBACK_FRAC:.0%} of video ({end_fb:.1f} s)"

    if valid.sum():
        return float(np.nanmedian(base[valid])), float(duration), \
            "all valid rows (insufficient early data)"
    return float("nan"), float("nan"), "no valid baseline rows"


def rpm_step_series(rows):
    """Return sorted (t_mid, rpm) arrays from protocol_rpm changes, plus
    rpm_min/rpm_max.  Falls back to NaN if column absent/all-NaN."""
    if "protocol_rpm" not in rows.columns:
        return np.array([]), np.array([]), np.nan, np.nan
    rpm = pd.to_numeric(rows["protocol_rpm"], errors="coerce").to_numpy(float)
    t = rows["seconds"].to_numpy(float)
    ok = np.isfinite(rpm) & np.isfinite(t)
    if not ok.any():
        return np.array([]), np.array([]), np.nan, np.nan
    order = np.argsort(t[ok])
    t_ok, r_ok = t[ok][order], rpm[ok][order]
    # collapse consecutive duplicates
    change = np.concatenate(([True], r_ok[1:] != r_ok[:-1]))
    t_ch = t_ok[change]
    r_ch = r_ok[change]
    # midpoints between changes for step plotting
    t_mid = np.concatenate(([t_ch[0]], 0.5 * (t_ch[1:] + t_ch[:-1])))
    return t_mid, r_ch, float(np.nanmin(r_ok)), float(np.nanmax(r_ok))


def protocol_annotation(proto_entry):
    """Compact protocol/spectral annotation string for titles/footers."""
    if proto_entry is None:
        return "protocol not in JSON"
    ptype = proto_entry.get("protocol_type", "?")
    conf = proto_entry.get("spectral_confidence")
    action = proto_entry.get("spectral_action")
    parts = [f"provisional {ptype} protocol"]
    if conf:
        parts.append(f"spectral {conf}")
    if action:
        parts.append(str(action).replace("_", " "))
    if not proto_entry.get("user_confirmed", False):
        parts.append("user review required")
    return "; ".join(parts)


def scale_calibration_info(proto_entry):
    """Return (px_per_mm, label) when a usable positive calibration exists."""
    sc = (proto_entry or {}).get("scale_calibration", {})
    try:
        ppm = float(sc.get("px_per_mm"))
    except (TypeError, ValueError):
        return None, "not mm-calibrated"
    if not np.isfinite(ppm) or ppm <= 0:
        return None, "not mm-calibrated"
    status = sc.get("status", "calibrated")
    confirmed = bool(sc.get("user_confirmed", False))
    qualifier = "confirmed" if confirmed else "provisional"
    return ppm, f"{qualifier} {status}, {ppm:.3f} px/mm"


def plot_video(video, rows, cyc, proto_entry, out_path):
    rows = rows.sort_values("seconds")
    cyc = cyc.sort_values("t_start_s") if len(cyc) else cyc
    t = rows["seconds"].to_numpy(float)
    tmax = float(np.nanmax(t)) if len(t) else 0.0

    ref_w, ref_end, ref_label = reference_width(rows)
    ref_ok = np.isfinite(ref_w) and ref_w != 0

    # ---------- row series ----------
    raw = rows["surface_weighted_width_px"].to_numpy(float)
    raw_in = (rows["qc_valid_pulse_input"].fillna(False).astype(bool)
              .to_numpy())
    fit = rows["pulse_fit_width_px"].to_numpy(float)
    fit_ok = rows["pulse_fit_valid"].fillna(False).astype(bool).to_numpy()
    base = rows["pulse_baseline_width_px"].to_numpy(float)
    base_ok = fit_ok  # baseline defined where the fit is valid
    spike = (rows["qc_motion_supported_width_spike"].fillna(0)
             .astype(float).to_numpy() == 1)

    pct = lambda w: (w - ref_w) / ref_w * 100.0 if ref_ok else np.full_like(
        w, np.nan, dtype=float)

    # ---------- cycle series ----------
    sys_t = cyc["t_systolic_s"].to_numpy(float) if len(cyc) else np.array([])
    dia_t = cyc["t_diastolic_s"].to_numpy(float) if len(cyc) else np.array([])
    sys_w = cyc["width_systolic_px"].to_numpy(float) if len(cyc) else np.array([])
    dia_w = cyc["width_diastolic_px"].to_numpy(float) if len(cyc) else np.array([])
    sys_tier = cyc["qc_systolic_width_use_tier"].fillna("other").astype(str) \
        .to_numpy() if len(cyc) else np.array([])
    dia_tier = cyc["qc_diastolic_width_use_tier"].fillna("other").astype(str) \
        .to_numpy() if len(cyc) else np.array([])

    rpm_t, rpm_v, rpm_min, rpm_max = rpm_step_series(rows)
    px_per_mm, scale_label = scale_calibration_info(proto_entry)

    fig, (ax, axp) = plt.subplots(
        2, 1, figsize=(13, 8.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 2]})

    # ===== top panel: pixel widths =====
    m_raw = raw_in & np.isfinite(raw)
    ax.plot(t[m_raw], raw[m_raw], ".", color=RAW_COLOR, ms=1.2, alpha=0.35,
            rasterized=True, label="raw surface-weighted width (pulse-input rows)")
    m_fit = np.isfinite(fit)
    ax.plot(t[m_fit], fit[m_fit], color=FIT_COLOR, lw=0.8, alpha=0.55,
            label="pulse-fit width (per-row)")
    m_base = base_ok & np.isfinite(base)
    ax.plot(t[m_base], base[m_base], color=BASE_COLOR, lw=1.4,
            label="pulse baseline width")

    _tier_scatter(ax, sys_t, sys_w, sys_tier, SYS_COLOR, s=16, alpha=0.85,
                  zorder=6)
    _tier_scatter(ax, dia_t, dia_w, dia_tier, DIA_COLOR, s=10, alpha=0.6,
                  zorder=4)
    # Explicit legend: colour encodes series; marker fill encodes QC tier.
    ax.legend(handles=[
        Line2D([0], [0], marker=".", color=RAW_COLOR, lw=0, ms=5,
               alpha=0.35, label="raw width (pulse-input rows)"),
        Line2D([0], [0], color=FIT_COLOR, lw=1.0, alpha=0.6,
               label="pulse-fit width"),
        Line2D([0], [0], color=BASE_COLOR, lw=1.4,
               label="pulse baseline"),
        Line2D([0], [0], marker="o", color=SYS_COLOR, lw=0, ms=4,
               label="systolic/max (good)"),
        Line2D([0], [0], marker="o", color=DIA_COLOR, lw=0, ms=4,
               alpha=0.7, label="diastolic/min (good)"),
        Line2D([0], [0], marker="o", color="gray", lw=0, ms=4,
               markerfacecolor="none", label="review tier"),
        Line2D([0], [0], marker="x", color="gray", lw=0, ms=4,
               label="low confidence"),
    ], fontsize=7, ncol=4, loc="upper right")

    # motion-spike rug ticks at top of top panel (subsampled if needed)
    if spike.any():
        ts = t[spike]
        if len(ts) > MAX_RUG_TICKS:
            idx = np.linspace(0, len(ts) - 1, MAX_RUG_TICKS).astype(int)
            ts = ts[np.unique(idx)]
        ytop = ax.get_ylim()[1]
        ax.plot(ts, np.full_like(ts, ytop), "|", color=SPIKE_COLOR, ms=4,
                alpha=0.5, zorder=7, label="motion-supported width spike")
        ax.set_ylim(ax.get_ylim())  # keep ticks at very top

    ax.set_ylabel("width (px)")
    if px_per_mm:
        axmm = ax.secondary_yaxis(
            "right", functions=(lambda y: y / px_per_mm,
                                lambda y: y * px_per_mm))
        axmm.set_ylabel("width (mm, provisional scale)", color="#555555")
        axmm.tick_params(axis="y", colors="#555555", labelsize=8)
    ax.grid(True, alpha=0.25, lw=0.5)

    # ===== bottom panel: percent change =====
    p_base = np.where(m_base, pct(base), np.nan)
    axp.plot(t, p_base, color=BASE_COLOR, lw=1.4,
             label="baseline % change")
    _tier_scatter(axp, sys_t, pct(sys_w), sys_tier, SYS_COLOR, s=12,
                  alpha=0.85, zorder=5)
    _tier_scatter(axp, dia_t, pct(dia_w), dia_tier, DIA_COLOR, s=7,
                  alpha=0.45, zorder=3)
    axp.legend(handles=[
        Line2D([0], [0], color=BASE_COLOR, lw=1.4,
               label="baseline % change"),
        Line2D([0], [0], marker="o", color=SYS_COLOR, lw=0, ms=4,
               label="systolic/max (good)"),
        Line2D([0], [0], marker="o", color=DIA_COLOR, lw=0, ms=4,
               alpha=0.7, label="diastolic/min (good)"),
        Line2D([0], [0], marker="o", color="gray", lw=0, ms=4,
               markerfacecolor="none", label="review tier"),
        Line2D([0], [0], marker="x", color="gray", lw=0, ms=4,
               label="low confidence"),
    ], fontsize=7, ncol=5, loc="upper right")

    axp.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    axp.set_ylabel("width change vs baseline (%)")
    axp.set_xlabel("time (s)")
    axp.grid(True, alpha=0.25, lw=0.5)

    # rpm step on secondary axis (bottom panel)
    rpm_note = ""
    if len(rpm_t):
        axr = axp.twinx()
        # build step vertices
        xs = np.concatenate(([t[0] if len(t) else 0.0], rpm_t, [tmax]))
        ys = np.concatenate(([rpm_v[0]], rpm_v, [rpm_v[-1]]))
        axr.step(xs, ys, where="post", color="#9467bd", lw=1.1, alpha=0.8,
                 label="protocol rpm")
        axr.set_ylabel("protocol rpm", color="#9467bd")
        axr.tick_params(axis="y", colors="#9467bd", labelsize=8)
        axr.set_ylim(0, max(30.0, np.nanmax(rpm_v) * 1.15))
        rpm_note = f"rpm {rpm_min:g}-{rpm_max:g}"
    else:
        rpm_note = "rpm n/a"

    if ref_ok:
        ref_txt = f"ref = {ref_w:.2f} px"
        if px_per_mm:
            ref_txt += f" ({ref_w / px_per_mm:.2f} mm)"
        ref_txt += f" ({ref_label})"
    else:
        ref_txt = "ref = n/a"
    width_scale_txt = ("PIXEL widths with provisional mm right axis"
                       if px_per_mm else "PIXEL widths (not mm-calibrated)")
    title = (f"{video}\n"
             f"vessel width time series - {width_scale_txt}; "
             f"bottom = within-video % change, {ref_txt}; {rpm_note}\n"
             f"{protocol_annotation(proto_entry)}; scale: {scale_label}")
    fig.suptitle(title, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)

    return {
        "ref_width_px": ref_w if ref_ok else np.nan,
        "ref_width_mm": (ref_w / px_per_mm) if ref_ok and px_per_mm else np.nan,
        "px_per_mm": px_per_mm if px_per_mm else np.nan,
        "scale_calibration": scale_label,
        "ref_window_s": ref_end if np.isfinite(ref_end) else np.nan,
        "ref_window_label": ref_label,
        "duration_s": tmax,
        "n_rows": int(len(rows)),
        "n_rows_pulse_input": int(raw_in.sum()),
        "n_rows_motion_spike": int(spike.sum()),
        "n_cycles": int(len(cyc)),
        "rpm_min": rpm_min,
        "rpm_max": rpm_max,
        "protocol_rpm_values": ",".join(
            f"{v:g}" for v in np.unique(rpm_v)) if len(rpm_t) else "",
        "output_filename": out_path.name,
    }


def plot_overview(per_video_series, out_path):
    """Small-multiples contact sheet of percent-change panel for all videos."""
    videos = list(per_video_series.keys())
    n = len(videos)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow),
                             sharex=False)
    axes = np.atleast_2d(axes)
    for i, vid in enumerate(videos):
        ax = axes.flat[i]
        d = per_video_series[vid]
        t = d["t"]
        p_base = d["p_base"]
        ax.plot(t, p_base, color=BASE_COLOR, lw=1.0)
        # systolic percent points, color by tier (simplified: good=filled,
        # else open gray)
        st = d["sys_t"]
        sw = d["sys_pct"]
        stier = d["sys_tier"]
        good = stier == TIER_GOOD
        other = ~good & np.isfinite(sw)
        ax.scatter(st[good], sw[good], s=4, marker="o", color=SYS_COLOR,
                   alpha=0.8, zorder=3)
        ax.scatter(st[other], sw[other], s=4, marker="o", facecolors="none",
                   edgecolors="gray", linewidths=0.5, alpha=0.6, zorder=3)
        # diastolic faint
        ax.scatter(d["dia_t"], d["dia_pct"], s=2, marker="o", color=DIA_COLOR,
                   alpha=0.35, zorder=2)
        ax.axhline(0, color="k", lw=0.4, alpha=0.4)
        ax.set_title(f"{vid}\nref={d['ref_w']:.1f}px  rpm "
                     f"{d['rpm_min']:g}-{d['rpm_max']:g}", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.2, lw=0.4)
        if d["rpm_t"].size:
            axr = ax.twinx()
            axr.step(np.concatenate(([t[0]], d["rpm_t"], [t[-1]])),
                     np.concatenate(([d["rpm_v"][0]], d["rpm_v"],
                                     [d["rpm_v"][-1]])),
                     where="post", color="#9467bd", lw=0.8, alpha=0.7)
            axr.set_yticks([])
            axr.set_ylim(0, max(30.0, np.nanmax(d["rpm_v"]) * 1.15))
    for j in range(n, nrow * ncol):
        axes.flat[j].axis("off")
    fig.suptitle("Dilation overview - percent change vs per-video baseline "
                 "reference (px widths, not mm-calibrated). Green=systolic, "
                 "orange=diastolic, purple step=rpm.", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    ap.add_argument("--cycles", type=Path, default=DEFAULT_CYCLES)
    ap.add_argument("--protocol-json", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading rows: {args.rows}")
    rows = pd.read_csv(args.rows, low_memory=False)
    print(f"reading cycles: {args.cycles}")
    cyc = pd.read_csv(args.cycles, low_memory=False)
    proto = json.loads(args.protocol_json.read_text())
    proto_videos = proto.get("videos", {})

    index_rows = []
    overview_series = {}
    fig_paths = []

    for video, rsub in rows.groupby("video", sort=True):
        csub = cyc[cyc["video"] == video] if len(cyc) else cyc
        out_path = args.output_dir / f"fig_dilation_timeseries_{video}.png"
        print(f"plotting {video}  rows={len(rsub)} cycles={len(csub)}")

        info = plot_video(video, rsub, csub, proto_videos.get(video), out_path)
        index_rows.append({"video": video, **info})
        fig_paths.append(out_path)

        # stash series for the overview contact sheet
        rsub_s = rsub.sort_values("seconds")
        ref_w = info["ref_width_px"]
        t = rsub_s["seconds"].to_numpy(float)
        base = rsub_s["pulse_baseline_width_px"].to_numpy(float)
        fit_ok = rsub_s["pulse_fit_valid"].fillna(False).astype(bool).to_numpy()
        m_base = fit_ok & np.isfinite(base)
        pct = (base - ref_w) / ref_w * 100.0 if np.isfinite(ref_w) else \
            np.full(len(base), np.nan)
        rpm_t, rpm_v, rpm_min, rpm_max = rpm_step_series(rsub_s)
        csub_s = csub.sort_values("t_start_s") if len(csub) else csub
        overview_series[video] = {
            "t": t, "p_base": np.where(m_base, pct, np.nan),
            "sys_t": csub_s["t_systolic_s"].to_numpy(float) if len(csub_s) else np.array([]),
            "sys_pct": ((csub_s["width_systolic_px"].to_numpy(float) - ref_w)
                        / ref_w * 100.0) if len(csub_s) and np.isfinite(ref_w) else np.array([]),
            "sys_tier": (csub_s["qc_systolic_width_use_tier"].fillna("other")
                         .astype(str).to_numpy() if len(csub_s) else np.array([])),
            "dia_t": csub_s["t_diastolic_s"].to_numpy(float) if len(csub_s) else np.array([]),
            "dia_pct": ((csub_s["width_diastolic_px"].to_numpy(float) - ref_w)
                        / ref_w * 100.0) if len(csub_s) and np.isfinite(ref_w) else np.array([]),
            "rpm_t": rpm_t, "rpm_v": rpm_v,
            "ref_w": ref_w, "rpm_min": rpm_min, "rpm_max": rpm_max,
        }

    # protocol metadata per video for index
    for rec in index_rows:
        v = rec["video"]
        pe = proto_videos.get(v, {})
        rec["protocol_type"] = pe.get("protocol_type", "")
        rec["spectral_confidence"] = pe.get("spectral_confidence", "")
        rec["spectral_action"] = pe.get("spectral_action", "")
        rec["review_status"] = pe.get("review_status", "")
        rec["user_confirmed"] = pe.get("user_confirmed", "")
        segs = pe.get("segments", [])
        rec["n_protocol_segments"] = len(segs)
        rec["protocol_segments"] = ";".join(
            f"{s.get('t_start_s')}-{s.get('t_end_s')}s:{s.get('rpm')}rpm"
            for s in segs)

    idx = pd.DataFrame(index_rows)
    idx_path = args.output_dir / "batch_dilation_timeseries_index.csv"
    idx.to_csv(idx_path, index=False)
    print(f"wrote {idx_path}")

    overview_path = args.output_dir / "batch_dilation_timeseries_overview.png"
    plot_overview(overview_series, overview_path)
    print(f"wrote {overview_path}")

    meta = {
        "method": {
            "description": "Per-video dilation time series from batch "
                           "wall-echo pulse-analysis outputs. Two panels: "
                           "pixel widths (top) and percent change vs a "
                           "per-video baseline reference (bottom).",
            "script": str(Path(__file__).name),
            "generated_utc": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc).isoformat(),
        },
        "inputs": {
            "rows": str(args.rows),
            "cycles_qc": str(args.cycles),
            "protocol_json": str(args.protocol_json),
        },
        "reference_width": {
            "definition": "median of pulse_baseline_width_px over rows with "
                           "finite baseline and pulse_fit_valid==1",
            "primary_window_s": REF_WINDOW_S,
            "fallback": f"first {REF_FALLBACK_FRAC:.0%} of video duration "
                        f"when fewer than {REF_MIN_ROWS} valid rows in "
                        "primary window; else all valid rows",
            "percent_formula": "(width_px - ref_width_px) / ref_width_px * 100",
            "caveat": "within-video relative measure only. When protocol "
                      "scale_calibration contains a positive px_per_mm value "
                      "the top panel adds a provisional mm right axis, but "
                      "percent change remains the scale-invariant endpoint. "
                      "Percent values are comparable within a video, not "
                      "necessarily across videos with different tracking geometry.",
        },
        "qc_marker_semantics": {
            "tiers": ["good", "review", "low_confidence"],
            "filled_marker": "good - width extremum supported by direct "
                             "evidence",
            "open_marker": "review - use with caution",
            "x_or_gray_marker": "low_confidence - treat as unreliable",
            "tier_columns": ["qc_systolic_width_use_tier",
                             "qc_diastolic_width_use_tier",
                             "qc_pulse_amplitude_use_tier"],
            "motion_spike_rug": "light red ticks at top of top panel mark "
                                "rows with qc_motion_supported_width_spike==1 "
                                "(subsampled to <=4000 per video)",
        },
        "rpm": {
            "source": "protocol_rpm column of the rows CSV (per-row, from "
                      "piecewise-constant protocol segments)",
            "plotting": "purple step line on secondary right axis of the "
                        "percent panel; purple step in overview",
        },
        "caveats": [
            "Widths are primarily pixel units from the rotated wall-echo "
            "axis; the mm right axis uses provisional auto-calibration until "
            "scale_calibration.user_confirmed is true.",
            "pulse_fit_width_px and pulse_baseline_width_px are model fits; "
            "raw surface_weighted_width_px is the direct measurement and is "
            "shown faintly for pulse-input rows only.",
            "Cycle systolic/diastolic markers sit at fitted extremum times "
            "(t_systolic_s / t_diastolic_s), not at row times.",
            "Protocol segments and spectral inferences in the protocol JSON "
            "are provisional and user-reviewable; review_status is recorded "
            "per video in the index CSV.",
            "Videos with few valid baseline rows use the fallback reference "
            "window (see ref_window_label in the index CSV).",
        ],
        "outputs": {
            "per_video_figures": [p.name for p in fig_paths],
            "overview": overview_path.name,
            "index": idx_path.name,
        },
    }
    meta_path = args.output_dir / "dilation_timeseries_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {meta_path}")
    print(f"done: {len(fig_paths)} figures")


if __name__ == "__main__":
    main()
