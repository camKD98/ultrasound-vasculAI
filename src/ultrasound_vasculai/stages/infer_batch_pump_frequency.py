#!/usr/bin/env python3
"""Infer constant pump rpm from full-video wall-width spectra.

This is a batch-onboarding aid, not a replacement for user protocol review.
It reads the tracked width time series, computes windowed integer-rpm spectral
coherence, and writes a user-reviewable updated protocol JSON. It is most
important for videos whose filename does not encode rpm (plain cutoff videos
and the ambiguous Day 2 acetylcholine video).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WIDTH_COL = "surface_weighted_width_px"
RPM_CANDIDATES = np.arange(5, 36)
SPEC_WIN_S = 20.0
SPEC_STEP_S = 10.0
SPEC_MIN_POINTS = 40
SPEC_MIN_SPAN_S = 15.0
DETREND_WINDOW_S = 60.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-csv", required=True,
                   help="Full-video consensus or motion-QC CSV/CSV.GZ")
    p.add_argument("--protocol-json", required=True)
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def rolling_median_detrend(y, dt, window_s=DETREND_WINDOW_S):
    win = int(round(window_s / max(dt, 1e-3)))
    if win % 2 == 0:
        win += 1
    win = max(win, 5)
    med = pd.Series(y).rolling(win, center=True, min_periods=max(3, win // 3)).median()
    return y - med.to_numpy()


def spectral_windows(video, t, y, ppr):
    rows = []
    tmin, tmax = float(np.nanmin(t)), float(np.nanmax(t))
    start = np.floor(tmin / SPEC_STEP_S) * SPEC_STEP_S
    while start < tmax:
        end = start + SPEC_WIN_S
        m = (t >= start) & (t < end) & np.isfinite(y)
        n = int(m.sum())
        span = float(t[m].max() - t[m].min()) if n else 0.0
        if n >= SPEC_MIN_POINTS and span >= SPEC_MIN_SPAN_S:
            tw = t[m]
            yw = y[m] - np.nanmean(y[m])
            denom = np.sum(np.abs(yw))
            if denom > 0:
                vals = []
                for rpm in RPM_CANDIDATES:
                    f = rpm * ppr / 60.0
                    dem = np.sum(yw * np.exp(-2j * np.pi * f * tw))
                    amp = 2.0 * abs(dem) / n
                    coh = abs(dem) / denom
                    vals.append((int(rpm), float(f), float(amp), float(coh)))
                best = max(vals, key=lambda z: z[3])
                center = 0.5 * (start + end)
                for rpm, f, amp, coh in vals:
                    rows.append({
                        "video": video,
                        "window_start_s": float(start),
                        "window_end_s": float(end),
                        "window_center_s": float(center),
                        "n_valid": n,
                        "rpm_candidate": rpm,
                        "pulse_freq_hz": f,
                        "spectral_amplitude_px": amp,
                        "spectral_coherence": coh,
                        "window_best_rpm": int(best[0]),
                        "window_best_coherence": float(best[3]),
                        "window_best_amplitude_px": float(best[2]),
                    })
        start += SPEC_STEP_S
    return rows


def summarize_video(video, wg, cfg, ppr, max_time):
    # Weight windows equally; their valid counts are normally very similar.
    agg = wg.groupby("rpm_candidate").agg(
        mean_coherence=("spectral_coherence", "mean"),
        median_coherence=("spectral_coherence", "median"),
        max_coherence=("spectral_coherence", "max"),
        mean_amplitude_px=("spectral_amplitude_px", "mean"),
    ).reset_index().sort_values("mean_coherence", ascending=False)
    idx = wg.groupby("window_start_s")["spectral_coherence"].idxmax()
    best_rows = wg.loc[idx]
    counts = best_rows["rpm_candidate"].value_counts()
    nwin = len(best_rows)

    if len(agg) == 0:
        return {
            "video": video, "inferred_rpm": np.nan, "confidence": "none",
            "action": "no_spectral_windows", "n_windows": 0,
        }, agg, best_rows

    best = agg.iloc[0]
    second = agg.iloc[1] if len(agg) > 1 else best
    best_rpm = int(best["rpm_candidate"])
    best_mean = float(best["mean_coherence"])
    separation = float(best_mean - second["mean_coherence"])
    best_frac = float(counts.get(best_rpm, 0) / max(nwin, 1))

    # Mean coherence is chronic evidence: a weak/no-response segment can make
    # the per-window best-rpm fraction low even when the correct rpm is
    # consistently strongest in usable segments. Separation from the runner-up
    # is therefore the main protection against arbitrary noise peaks.
    if best_mean >= 0.25 and separation >= 0.08:
        conf = "high"
    elif best_mean >= 0.15 and separation >= 0.04:
        conf = "medium"
    else:
        conf = "low"

    segments = cfg.get("segments", [])
    existing_rpm = float(segments[0]["rpm"]) if segments else np.nan
    action = "retain_existing"
    final_rpm = existing_rpm

    if not segments:
        # Analyzer requires a nonempty rpm track, so even a low-confidence
        # inference is useful as an explicitly reviewable placeholder.
        final_rpm = float(best_rpm)
        action = "fill_missing_with_inferred"
    elif conf in {"high", "medium"} and abs(existing_rpm - best_rpm) > 0.5:
        final_rpm = float(best_rpm)
        action = "replace_existing_mismatch"
    elif conf in {"high", "medium"}:
        action = "confirm_existing"

    return {
        "video": video,
        "existing_rpm": existing_rpm,
        "inferred_rpm": float(best_rpm),
        "final_rpm": final_rpm,
        "confidence": conf,
        "action": action,
        "n_windows": int(nwin),
        "best_mean_coherence": best_mean,
        "second_rpm": int(second["rpm_candidate"]),
        "second_mean_coherence": float(second["mean_coherence"]),
        "coherence_separation": separation,
        "best_window_fraction": best_frac,
        "best_mean_amplitude_px": float(best["mean_amplitude_px"]),
        "max_time_s": float(max_time),
    }, agg, best_rows


def infer_step_schedule(wg, existing_segments, max_time,
                        labels=(7, 14, 21, 28, 21, 14, 7), min_windows=3):
    """Infer transition times for the fixed symmetric 7-14-21-28-21-14-7
    sequence by dynamic programming over windowed spectral coherence.

    Window starts are used as transition coordinates. Because windows are
    20 s long and overlap by 10 s, these are approximate to roughly +/-10 s;
    that is sufficient for the integrated-phase pulse model and is explicitly
    recorded as reviewable inference.
    """
    piv = wg.pivot_table(index="window_start_s", columns="rpm_candidate",
                         values="spectral_coherence", aggfunc="first").sort_index()
    if piv.shape[0] < len(labels) * min_windows:
        return None
    missing = [r for r in labels if r not in piv.columns]
    if missing:
        return None
    starts = piv.index.to_numpy(float)
    C = np.column_stack([piv[int(r)].to_numpy(float) for r in labels])
    n, nseg = C.shape[0], len(labels)
    pref = np.vstack([np.zeros((1, nseg)), np.cumsum(C, axis=0)])

    def seg_score(a, b, k):
        return float(pref[b, k] - pref[a, k])

    D = np.full((nseg + 1, n + 1), -np.inf)
    ptr = np.full((nseg + 1, n + 1), -1, dtype=int)
    D[0, 0] = 0.0
    for k in range(1, nseg + 1):
        for j in range(k * min_windows, n + 1):
            lo = (k - 1) * min_windows
            hi = j - min_windows
            for i in range(lo, hi + 1):
                val = D[k - 1, i] + seg_score(i, j, k - 1)
                if val > D[k, j]:
                    D[k, j] = val
                    ptr[k, j] = i
    if not np.isfinite(D[nseg, n]):
        return None
    bounds = []
    j = n
    for k in range(nseg, 0, -1):
        i = int(ptr[k, j])
        if i < 0:
            return None
        bounds.append((i, j))
        j = i
    bounds = bounds[::-1]

    # Boundary coordinate = first window start assigned to the new segment.
    transitions = [float(starts[a]) for a, _ in bounds[1:]]
    inferred_score = float(D[nseg, n] / n)

    # Score the existing/copied schedule on the same window-start assignments.
    copied_score = np.nan
    if existing_segments:
        trans_existing = [float(s["t_start_s"]) for s in existing_segments[1:]]
        assign = np.searchsorted(np.asarray(trans_existing), starts, side="right")
        assign = np.clip(assign, 0, nseg - 1)
        copied_score = float(np.mean([C[i, int(assign[i])] for i in range(n)]))

    segments = []
    boundary_times = [0.0] + transitions + [float(np.ceil(max_time))]
    for k, rpm in enumerate(labels):
        segments.append({
            "t_start_s": float(boundary_times[k]),
            "t_end_s": float(boundary_times[k + 1]),
            "rpm": float(rpm),
            "label": f"{rpm}rpm",
        })
    return {
        "segments": segments,
        "transition_times_s": transitions,
        "mean_coherence": inferred_score,
        "copied_mean_coherence": copied_score,
        "improvement_over_copied": inferred_score - copied_score,
        "window_start_bounds": [[float(starts[a]), float(starts[b - 1])] for a, b in bounds],
    }


def plot_summary(window_df, summary_df, out_png):
    videos = list(summary_df.sort_values("video")["video"])
    fig, axes = plt.subplots(len(videos), 2, figsize=(12, 0.85 * len(videos) + 1), squeeze=False)
    for i, video in enumerate(videos):
        wg = window_df[window_df.video == video]
        summ = summary_df[summary_df.video == video].iloc[0]
        ax = axes[i, 0]
        if len(wg):
            idx = wg.groupby("window_start_s")["spectral_coherence"].idxmax()
            br = wg.loc[idx].sort_values("window_start_s")
            ax.scatter(br["window_center_s"], br["rpm_candidate"],
                       c=br["spectral_coherence"], vmin=0, vmax=0.7, cmap="viridis", s=10)
            ax.set_ylim(4, 36)
        ax.set_yticks([7, 14, 21, 28])
        ax.tick_params(labelsize=6)
        ax.set_ylabel(video.replace("Day_", "D").replace("2024", " 24").replace("2023", " 23"), fontsize=5, rotation=0, ha="right", va="center")
        if i == 0:
            ax.set_title("best rpm by 20 s window", fontsize=9)
        ax2 = axes[i, 1]
        if len(wg):
            agg = wg.groupby("rpm_candidate")["spectral_coherence"].mean()
            ax2.bar(agg.index, agg.values, width=0.8, color="#4c78a8")
            rpm = summ.get("final_rpm", np.nan)
            if np.isfinite(rpm):
                ax2.axvline(rpm, color="red", lw=0.8, alpha=0.7)
        ax2.set_xlim(4, 36)
        ax2.tick_params(labelsize=6)
        if i == 0:
            ax2.set_title("mean coherence by rpm; red=chosen", fontsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("time (s)" if ax is axes[-1, 0] else "rpm", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = json.loads(Path(args.protocol_json).read_text(encoding="utf-8"))
    ppr = float(proto.get("pulses_per_revolution", 4))

    df = pd.read_csv(args.input_csv)
    required = {"video", "seconds", WIDTH_COL, "evidence_fraction", "n_q_nonfallback"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"missing columns in input: {missing}")

    finite = np.isfinite(df[WIDTH_COL].astype(float))
    evid = (df["evidence_fraction"].astype(float) > 0) & (df["n_q_nonfallback"].astype(float) > 0)
    if "qc_motion_supported_width_spike" in df.columns:
        evid &= df["qc_motion_supported_width_spike"].astype(int) != 1
    if "qc_valid_pulse_input" in df.columns:
        # Do not require the protocol-dependent pulse-input mask here; it may
        # not exist yet for unknown rpm videos. Width/evidence/spike filters
        # above are the protocol-independent part.
        pass
    use = finite & evid

    all_rows = []
    summaries = []
    aggs = {}
    best_tracks = {}
    for video, g in df.loc[use].groupby("video"):
        cfg = proto.get("videos", {}).get(video, {})
        g = g.sort_values("seconds")
        t = g["seconds"].to_numpy(float)
        y = g[WIDTH_COL].to_numpy(float)
        if len(t) < SPEC_MIN_POINTS:
            continue
        # Exclude protocol-declared unusable tails from the spectral evidence.
        end = cfg.get("analysis_end_s")
        if end is not None:
            keep = t < float(end)
            t, y = t[keep], y[keep]
        if len(t) < SPEC_MIN_POINTS:
            continue
        dt = float(np.median(np.diff(t)))
        dy = rolling_median_detrend(y, dt)
        rows = spectral_windows(video, t, dy, ppr)
        if not rows:
            continue
        wg = pd.DataFrame(rows)
        summ, agg, best_rows = summarize_video(video, wg, cfg, ppr, float(np.max(t)))
        summaries.append(summ)
        aggs[video] = agg
        best_tracks[video] = best_rows
        all_rows.append(wg)

    if not summaries:
        raise RuntimeError("no videos had enough valid width data for spectral inference")

    window_df = pd.concat(all_rows, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    window_csv = out_dir / "batch_pump_frequency_windows.csv"
    summary_csv = out_dir / "batch_pump_frequency_inference.csv"
    window_df.to_csv(window_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    # Update only constant/unknown videos. Step protocols retain their copied
    # segment timing and are reviewed through the spectral validation figures.
    updated = json.loads(json.dumps(proto))
    for row in summaries:
        video = row["video"]
        cfg = updated.setdefault("videos", {}).setdefault(video, {})
        ptype = cfg.get("protocol_type", "unknown")
        if ptype == "step":
            wg = window_df[window_df.video == video]
            step_inf = infer_step_schedule(wg, cfg.get("segments", []),
                                           row.get("max_time_s", np.nan))
            if step_inf is not None:
                cfg["spectral_step_inference"] = {
                    "transition_times_s": step_inf["transition_times_s"],
                    "mean_coherence": step_inf["mean_coherence"],
                    "copied_mean_coherence": step_inf["copied_mean_coherence"],
                    "improvement_over_copied": step_inf["improvement_over_copied"],
                }
                # Small differences are expected from overlapping windows and
                # transition-straddling windows. Larger coherent improvements
                # indicate that the copied Day-1 timing really is mismatched.
                if step_inf["improvement_over_copied"] >= 0.015:
                    cfg["segments"] = step_inf["segments"]
                    cfg["protocol_source"] = "spectral_step_timing_inference"
                    cfg["spectral_action"] = "replace_step_timing"
                else:
                    cfg["spectral_action"] = "retain_copied_step_timing"
            else:
                cfg["spectral_action"] = "step_inference_unavailable"
            cfg["user_confirmed"] = False
            cfg["review_status"] = "step_timing_requires_user_review"
            cfg["spectral_review_note"] = "inspect windowed spectral validation before final interpretation; transition times are approximate to about +/-10 s"
            continue
        final_rpm = row.get("final_rpm", np.nan)
        if not np.isfinite(final_rpm):
            continue
        end = None
        if cfg.get("segments"):
            end = cfg["segments"][0].get("t_end_s")
        if end is None or not np.isfinite(float(end)):
            end = float(np.ceil(row["max_time_s"]))
        cfg["protocol_type"] = "constant"
        cfg["segments"] = [{
            "t_start_s": 0.0,
            "t_end_s": float(end),
            "rpm": float(final_rpm),
            "label": f"{int(final_rpm)}rpm",
        }]
        cfg["protocol_source"] = "spectral_inference_from_tracked_width"
        cfg["spectral_confidence"] = row["confidence"]
        cfg["spectral_action"] = row["action"]
        cfg["spectral_inferred_rpm"] = row["inferred_rpm"]
        cfg["spectral_best_mean_coherence"] = row["best_mean_coherence"]
        cfg["spectral_best_window_fraction"] = row["best_window_fraction"]
        cfg["user_confirmed"] = False
        cfg["review_status"] = "spectral_inference_requires_user_review"

    updated_json = out_dir / "pump_protocol_batch_spectral.json"
    updated_json.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    fig_png = out_dir / "batch_pump_frequency_inference.png"
    plot_summary(window_df, summary_df, fig_png)

    print("wrote", window_csv)
    print("wrote", summary_csv)
    print("wrote", updated_json)
    print("wrote", fig_png)
    cols = ["video", "existing_rpm", "inferred_rpm", "final_rpm", "confidence", "action",
            "best_mean_coherence", "best_window_fraction"]
    print(summary_df[cols].sort_values(["confidence", "video"]).to_string(index=False))


if __name__ == "__main__":
    main()
