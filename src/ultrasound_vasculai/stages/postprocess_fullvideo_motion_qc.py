#!/usr/bin/env python
"""Post-hoc motion/width QC diagnostics for full-video consensus tracking.

Adds *diagnostic-only* columns to
``results/wall_echo_axis_fullvideo/wall_echo_axis_fullvideo_consensus.csv.gz``:

Width diagnostics (per video, never modifies measured widths):
  * ``qc_width_baseline_px``  - centred rolling MEDIAN of
    ``surface_weighted_width_px`` over ~0.8 s of analysed frames
    (index-centred; analysed rows are ~uniformly spaced at the tracking
    stride, so a row-count window derived from the median analysed-frame
    interval is a reasonable approximation of a time window).
  * ``qc_width_resid_px``     - width - baseline.
  * ``qc_width_jump_px_s``    - frame-to-frame width change / seconds
    (px/s, signed; first analysed frame of each video is NaN).
  * ``qc_width_spike``        - conservative 0/1 flag for ISOLATED brief
    excursions (runs of 1..N analysed rows, N chosen so the run spans
    <= ``--spike-max-duration-s`` seconds) whose |residual| exceeds a
    robust threshold AND which immediately revert to near-baseline on
    both sides.  Broad/sustained changes produce long runs and are NOT
    flagged.  ``quality_flag`` and all measured columns are untouched.

Motion diagnostics (per video):
  * Each source video is decoded ONCE, sequentially; only frames whose
    ``frame_idx`` appears in the consensus are retained (as small
    preprocessed patches - no full frames are stored).
  * Global translation between consecutive ANALYSED frames is estimated
    with ``cv2.phaseCorrelate`` on a grayscale, high-passed, Hann-windowed
    subregion around the vessel ROI (``legacy_roi_xywh`` from
    ``prompt_config_multipoint.json``, expanded and clipped to
    ``crop_xywh``).
  * Columns: ``qc_motion_dx_px``, ``qc_motion_dy_px``,
    ``qc_motion_mag_px``, ``qc_motion_dt_s``, ``qc_motion_mag_per_s``,
    ``qc_motion_response``, ``qc_motion_z``, ``qc_motion_flag``.
    The z-score/flag are robust (median/MAD) per video on
    ``mag_per_s``.  NOTE: ``cv2.phaseCorrelate(p, p)`` has a nonzero
    self-bias on some patch shapes (0.5 px observed on nitroglycerin);
    it is estimated once per video from the first analysed patch and
    subtracted from every shift (stored per video in metadata).
  * ``qc_motion_supported_width_spike`` - width spikes whose +/-0.25 s
    neighbourhood contains strong motion outliers (local max z > 8).
    Permissive covariate link only.
    Probe motion is a covariate/diagnostic only - ultrasound tissue
    motion is non-rigid and pulsatile, so phase correlation is noisy and
    must not be treated as ground truth.

Outputs (under ``--output-dir``, default
``modern_prototype/results/wall_echo_axis_fullvideo/motion_qc/``):
  * ``wall_echo_axis_fullvideo_motion_qc.csv.gz``
  * ``motion_qc_metadata.json``
  * ``fig_motion_qc_<video>.png`` per video
  * ``fig_motion_qc_nitro_zoom_<tag>.png`` zoom panels for nitroglycerin
  * ``nitro_known_frames_motion_qc.csv`` validation extract

Run (WSL):
    python \\
        modern_prototype/postprocess_fullvideo_motion_qc.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # modern_prototype/
REPO = HERE.parent                               # UltrasoundAudit/

DEFAULT_CONSENSUS = (REPO / "modern_prototype/results/wall_echo_axis_fullvideo/"
                     "wall_echo_axis_fullvideo_consensus.csv.gz")
DEFAULT_MANIFEST = HERE / "experiment_manifest.csv"
DEFAULT_PROMPT = HERE / "prompt_config_multipoint.json"
DEFAULT_SOURCE_ROOT = "./videos"
DEFAULT_OUT = (REPO / "modern_prototype/results/wall_echo_axis_fullvideo/"
               "motion_qc")

WIDTH_COL = "surface_weighted_width_px"

# Known nitroglycerin probe-adjustment frames (user-identified) + zoom windows.
KNOWN_NITRO_FRAMES = [21672, 22500, 22503, 22512, 39750]
NITRO_ZOOM_WINDOWS_S = [("zoom1_360_378s", 360.0, 378.0),
                        ("zoom2_662_666s", 662.0, 666.0)]


def slugify(video):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", video)


# ---------------------------------------------------------------- width QC

def add_width_diagnostics(df, baseline_half_window_s=0.4,
                          spike_sigma_mult=3.0, spike_min_resid_px=2.5,
                          spike_max_duration_s=0.6):
    """Add qc_width_* columns in-place per video. Returns params dict."""
    params = {}
    df["qc_width_baseline_px"] = np.nan
    df["qc_width_resid_px"] = np.nan
    df["qc_width_jump_px_s"] = np.nan
    df["qc_width_spike"] = 0

    for video, idx in df.groupby("video", sort=False).groups.items():
        sub = df.loc[idx].sort_values("frame_idx")
        pos = sub.index  # labels in original df order
        w = sub[WIDTH_COL].astype(float)
        t = sub["seconds"].astype(float)
        finite = np.isfinite(w) & np.isfinite(t)

        # --- centred rolling-median baseline -------------------------
        # analysed rows are ~uniformly spaced; window rows derived from
        # the median analysed-frame interval approximates a time window.
        dt = np.diff(t[finite].to_numpy()) if finite.sum() > 1 else np.array([])
        dt_med = float(np.median(dt[dt > 0])) if len(dt) else np.nan
        if not np.isfinite(dt_med) or dt_med <= 0:
            dt_med = 1.0 / 60.0
        n_win = int(round(2.0 * baseline_half_window_s / dt_med))
        n_win = max(5, n_win)
        if n_win % 2 == 0:
            n_win += 1
        n_win = min(n_win, 151)

        wser = w.where(finite)
        baseline = (wser.rolling(n_win, center=True,
                                 min_periods=max(3, n_win // 3)).median())
        resid = wser - baseline

        # --- robust residual scale ------------------------------------
        r = resid.to_numpy(dtype=float)
        rr = r[np.isfinite(r)]
        if len(rr) >= 10:
            mad = float(np.median(np.abs(rr - np.median(rr))))
            sigma = 1.4826 * mad
        else:
            sigma = np.nan
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = float(np.nanstd(rr)) if len(rr) else np.nan
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = 1.0
        thr = max(spike_sigma_mult * sigma, spike_min_resid_px)
        max_run_frames = max(2, int(np.ceil(spike_max_duration_s / dt_med)))

        # --- isolated-excursion (spike) detection ---------------------
        # Runs are SIGN-CONSISTENT (resid > thr or resid < -thr) so that a
        # positive bump followed by a brief negative undershoot (typical of
        # a probe shift) does not merge into one long run.  A run is flagged
        # only if it is short (<= max_run_frames rows AND <=
        # spike_max_duration_s) AND the residual settles back within +-thr
        # within `settle_lookahead` analysed rows on BOTH sides (where
        # available).  Sustained/broad changes never settle and are NOT
        # flagged; genuine pulsatility may still produce a few flags -
        # this is a diagnostic, not a deletion.
        settle_lookahead = 6
        n = len(r)
        pos_mask = np.isfinite(r) & (r > thr)
        neg_mask = np.isfinite(r) & (r < -thr)
        spike = np.zeros(n, dtype=np.int8)

        def settles(mask_high, i, j):
            """Check |resid|<=thr occurs within lookahead on both sides."""
            ok = True
            # left side (rows i-1 down to i-lookahead)
            left = False
            for k in range(i - 1, max(-1, i - 1 - settle_lookahead), -1):
                if np.isfinite(r[k]) and abs(r[k]) <= thr:
                    left = True
                    break
            right = False
            for k in range(j + 1, min(n, j + 1 + settle_lookahead)):
                if np.isfinite(r[k]) and abs(r[k]) <= thr:
                    right = True
                    break
            # edges: require the available side(s) to settle
            has_left = i > 0
            has_right = j < n - 1
            if has_left and not left:
                ok = False
            if has_right and not right:
                ok = False
            if not has_left and not has_right:
                ok = False
            return ok

        tt = t.to_numpy(dtype=float)
        for high in (pos_mask, neg_mask):
            i = 0
            while i < n:
                if not high[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n and high[j + 1]:
                    j += 1
                run_len = j - i + 1
                dur = (tt[j] - tt[i]) + dt_med \
                    if np.isfinite(tt[j] - tt[i]) else np.inf
                if (run_len <= max_run_frames
                        and dur <= spike_max_duration_s
                        and settles(high, i, j)):
                    spike[i:j + 1] = 1
                i = j + 1

        # frame-to-frame jump (px/s), signed
        dw = np.diff(wser.to_numpy(dtype=float))
        dts = np.diff(t.to_numpy(dtype=float))
        jump = np.full(n, np.nan)
        ok = np.isfinite(dw) & np.isfinite(dts) & (dts > 0)
        jump[1:][ok] = dw[ok] / dts[ok]

        df.loc[pos, "qc_width_baseline_px"] = baseline.to_numpy()
        df.loc[pos, "qc_width_resid_px"] = resid.to_numpy()
        df.loc[pos, "qc_width_jump_px_s"] = jump
        df.loc[pos, "qc_width_spike"] = spike

        params[video] = {
            "n_analysed_rows": int(n),
            "median_analysed_dt_s": float(dt_med),
            "baseline_window_rows": int(n_win),
            "baseline_window_s_approx": float(n_win * dt_med),
            "resid_sigma_px": float(sigma),
            "spike_resid_threshold_px": float(thr),
            "spike_max_duration_s": float(spike_max_duration_s),
            "spike_max_run_frames": int(max_run_frames),
            "n_width_spikes": int(spike.sum()),
        }
    return params


# ------------------------------------------------------------ motion QC

def _clamp_box(box, x0, y0, x1, y1):
    """Clamp [x0,y0,x1,y1] box inside integer frame bounds."""
    x0 = int(max(box[0], x0)); y0 = int(max(box[1], y0))
    x1 = int(min(box[2], x1)); y1 = int(min(box[3], y1))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    return x0, y0, x1 - x0, y1 - y0


def motion_subregion_xywh(cfg_video):
    """Pick a textured subregion for phase correlation.

    Preference: expanded legacy vessel ROI clipped to the tracking crop;
    then expanded box_xyxy clipped to crop; then centre 60% of crop.
    """
    crop = cfg_video.get("crop_xywh")
    if not crop:
        return None
    cx, cy, cw, ch = [int(v) for v in crop]
    fx0, fy0, fx1, fy1 = cx, cy, cx + cw, cy + ch

    def expand(box_xyxy, factor):
        bx0, by0, bx1, by1 = [float(v) for v in box_xyxy]
        bw, bh = bx1 - bx0, by1 - by0
        ex, ey = bw * (factor - 1) / 2, bh * (factor - 1) / 2
        return _clamp_box([bx0 - ex, by0 - ey, bx1 + ex, by1 + ey],
                          fx0, fy0, fx1, fy1)

    roi = cfg_video.get("legacy_roi_xywh")
    if roi:
        r = expand([roi[0], roi[1], roi[0] + roi[2], roi[1] + roi[3]], 1.4)
        if r:
            return r, "legacy_roi_expanded1.4_in_crop"
    box = cfg_video.get("box_xyxy")
    if box:
        r = expand(box, 1.5)
        if r:
            return r, "box_xyxy_expanded1.5_in_crop"
    # centre 60% of crop
    mx, my = int(cw * 0.2), int(ch * 0.2)
    r = _clamp_box([cx + mx, cy + my, cx + cw - mx, cy + ch - my],
                   fx0, fy0, fx1, fy1)
    return (r, "crop_centre60") if r else (None, "none")


def _prep_patch(frame_bgr, xywh):
    """Grayscale -> high-pass -> Hann window, float32."""
    x, y, w, h = xywh
    g = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32) / 255.0
    # mild high-pass to emphasise tissue texture over slow gain drift
    blur = cv2.GaussianBlur(g, (0, 0), sigmaX=8.0)
    hp = g - blur
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    return (hp * win).astype(np.float32)


def estimate_motion_for_video(video, rel, source_root, needed_fids, xywh):
    """Decode video once; phase-correlate consecutive analysed frames.

    Returns a DataFrame with one row per needed frame_idx plus
    qc_motion_* columns.  ``needed_fids`` must be sorted unique ints.
    Only small preprocessed patches are held in memory - no full frames.
    """
    path = Path(source_root) / rel
    order = sorted(int(f) for f in needed_fids)
    needed = set(order)
    recs = {f: {} for f in order}

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  WARNING: could not open {path}")
        return pd.DataFrame()
    last_needed = order[-1]
    prev_patch = None
    prev_fid = None
    bias = None          # (bx, by) self-correlation bias, px
    idx = 0
    n_pairs = 0
    t0 = time.time()
    while idx <= last_needed:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx in needed:
            patch = _prep_patch(frame, xywh)
            if prev_patch is not None:
                (dx, dy), resp = cv2.phaseCorrelate(prev_patch, patch)
                if bias is not None:
                    dx -= bias[0]
                    dy -= bias[1]
                recs[idx].update({
                    "qc_motion_dx_px": float(dx),
                    "qc_motion_dy_px": float(dy),
                    "qc_motion_mag_px": float(np.hypot(dx, dy)),
                    "qc_motion_dt_frames": float(idx - prev_fid),
                    "qc_motion_response": float(resp),
                })
                n_pairs += 1
            else:
                recs[idx].update({k: np.nan for k in (
                    "qc_motion_dx_px", "qc_motion_dy_px",
                    "qc_motion_mag_px", "qc_motion_dt_frames",
                    "qc_motion_response")})
                # Self-calibration: cv2.phaseCorrelate(p, p) is NOT
                # guaranteed to return (0,0) for every patch shape/content
                # (observed: (0.5, 0) px bias on the nitroglycerin patch,
                # ~0 on the others).  Estimate the bias once from the
                # first patch and subtract it from all subsequent shifts.
                (bx, by), _bresp = cv2.phaseCorrelate(patch, patch)
                bias = (float(bx), float(by))
            prev_patch = patch
            prev_fid = idx
        idx += 1
    cap.release()

    out = pd.DataFrame([{"frame_idx": f, **recs[f]} for f in order])
    out.attrs["decode_seconds"] = time.time() - t0
    out.attrs["n_analysed_needed"] = len(order)
    out.attrs["n_motion_pairs"] = n_pairs
    out.attrs["phase_correlate_self_bias_px"] = bias
    return out


def add_motion_columns(df, manifest, prompt_cfg, source_root,
                       motion_z_threshold=5.0, motion_mag_per_s_min=1.5,
                       support_z_threshold=8.0, support_window_s=0.25):
    """Return (df_with_motion_cols, meta). Does not modify input df."""
    meta = {"videos": {}, "subregion": {}}
    man = manifest.drop_duplicates("video").set_index("video") \
        if not manifest.empty else manifest
    pcfg = json.loads(Path(prompt_cfg).read_text(encoding="utf-8")) \
        if Path(prompt_cfg).exists() else {"videos": {}}
    pcfg_videos = pcfg.get("videos", {})

    motion_all = []
    for video, g in df.groupby("video", sort=False):
        fids = np.sort(g["frame_idx"].unique())
        cfg_v = pcfg_videos.get(video, {})
        xywh, how = motion_subregion_xywh(cfg_v)
        meta["subregion"][video] = {"xywh": xywh, "method": how}
        if xywh is None:
            print(f"  {video}: no motion subregion; skipping")
            continue
        rel = ""
        if not man.empty and video in man.index:
            rel = str(man.loc[video, "video_relpath"])
        if not rel:
            print(f"  {video}: no relpath in manifest; skipping motion")
            continue
        print(f"  {video}: decoding {rel} once "
              f"({len(fids)} analysed frames)...")
        mv = estimate_motion_for_video(video, rel, source_root, fids, xywh)
        if mv.empty:
            print(f"  {video}: motion estimation failed")
            meta["videos"][video] = {"error": "decode_failed"}
            continue
        mv["video"] = video
        motion_all.append(mv)
        bias = mv.attrs.get("phase_correlate_self_bias_px")
        meta["videos"][video] = {
            "n_analysed_needed": int(mv.attrs.get("n_analysed_needed", 0)),
            "n_motion_pairs": int(mv.attrs.get("n_motion_pairs", 0)),
            "decode_seconds": float(mv.attrs.get("decode_seconds", 0.0)),
            "phase_correlate_self_bias_px": (
                [float(bias[0]), float(bias[1])] if bias is not None else None),
        }

    if not motion_all:
        for c in ("qc_motion_dx_px", "qc_motion_dy_px", "qc_motion_mag_px",
                  "qc_motion_dt_frames", "qc_motion_dt_s",
                  "qc_motion_mag_per_s", "qc_motion_response",
                  "qc_motion_z", "qc_motion_flag",
                  "qc_motion_max_z_local",
                  "qc_motion_max_mag_per_s_local",
                  "qc_motion_supported_width_spike"):
            df[c] = np.nan
        return df, meta

    mdf = pd.concat(motion_all, ignore_index=True)
    # dt_s and mag_per_s from consensus 'seconds' (authoritative timing)
    sec = df[["video", "frame_idx", "seconds"]].drop_duplicates(
        ["video", "frame_idx"])
    mdf = mdf.merge(sec, on=["video", "frame_idx"], how="left")
    mdf["qc_motion_dt_s"] = mdf.groupby("video")["seconds"].diff()
    mdf["qc_motion_mag_per_s"] = mdf["qc_motion_mag_px"] / mdf["qc_motion_dt_s"]

    # robust z per video on mag_per_s
    zcol = np.full(len(mdf), np.nan)
    for video, idx in mdf.groupby("video", sort=False).groups.items():
        vals = mdf.loc[idx, "qc_motion_mag_per_s"].to_numpy(dtype=float)
        vv = vals[np.isfinite(vals)]
        if len(vv) < 10:
            continue
        med = np.median(vv)
        mad = np.median(np.abs(vv - med))
        sig = 1.4826 * mad if mad > 0 else np.std(vv)
        if sig <= 0 or not np.isfinite(sig):
            continue
        zcol[mdf.index.get_indexer(idx)] = (vals - med) / sig
    mdf["qc_motion_z"] = zcol
    # Permissive diagnostic flag (NOT a standalone probe-motion detector):
    # strong robust outlier vs the video's own motion AND a modest absolute
    # speed floor.  Ultrasound tissue motion is non-rigid/pulsatile, so this
    # flags "unusually large apparent image motion", nothing more.
    mdf["qc_motion_flag"] = (
        (mdf["qc_motion_z"] > motion_z_threshold)
        & (mdf["qc_motion_mag_per_s"] > motion_mag_per_s_min)
    ).astype("int8")

    keep = ["video", "frame_idx", "qc_motion_dx_px", "qc_motion_dy_px",
            "qc_motion_mag_px", "qc_motion_dt_frames", "qc_motion_dt_s",
            "qc_motion_mag_per_s", "qc_motion_response", "qc_motion_z",
            "qc_motion_flag"]
    mdf = mdf[keep]

    before = len(df)
    out = df.merge(mdf, on=["video", "frame_idx"], how="left",
                   validate="m:1")
    assert len(out) == before, "motion merge changed row count"

    # ---- motion-supported width spikes -------------------------------
    # For every analysed row, max corrected-motion z and mag_per_s within
    # +/- support_window_s (time-based neighbourhood).  A width spike is
    # "motion-supported" if its neighbourhood contains STRONG motion
    # outliers (z > support_z_threshold) - a permissive covariate link,
    # not a claim of true probe motion.
    out["qc_motion_max_z_local"] = np.nan
    out["qc_motion_max_mag_per_s_local"] = np.nan
    out["qc_motion_supported_width_spike"] = 0
    for video, idx in out.groupby("video", sort=False).groups.items():
        sub_idx = out.index.get_indexer(idx)
        g = out.iloc[sub_idx].sort_values("frame_idx")
        sec = g["seconds"].to_numpy(dtype=float)
        z = g["qc_motion_z"].to_numpy(dtype=float)
        mps = g["qc_motion_mag_per_s"].to_numpy(dtype=float)
        spike = g["qc_width_spike"].to_numpy()
        n = len(g)
        maxz = np.full(n, np.nan)
        maxm = np.full(n, np.nan)
        for i in range(n):
            if not np.isfinite(sec[i]):
                continue
            l = np.searchsorted(sec, sec[i] - support_window_s)
            r = np.searchsorted(sec, sec[i] + support_window_s,
                                side="right")
            zz = z[l:r]
            mm = mps[l:r]
            zz = zz[np.isfinite(zz)]
            mm = mm[np.isfinite(mm)]
            if len(zz):
                maxz[i] = zz.max()
            if len(mm):
                maxm[i] = mm.max()
        supported = ((spike == 1)
                     & np.isfinite(maxz)
                     & (maxz > support_z_threshold))
        # write back via positional iloc on the sorted frame order
        pos_in_group = g.index  # labels in out, sorted by frame_idx
        out.loc[pos_in_group, "qc_motion_max_z_local"] = maxz
        out.loc[pos_in_group, "qc_motion_max_mag_per_s_local"] = maxm
        out.loc[pos_in_group, "qc_motion_supported_width_spike"] = \
            supported.astype("int8")
        meta["videos"].setdefault(video, {}).update({
            "n_motion_supported_width_spikes": int(supported.sum()),
            "motion_support_window_s": float(support_window_s),
            "motion_support_z_threshold": float(support_z_threshold),
        })

    for video, g in mdf.groupby("video"):
        vv = g["qc_motion_mag_per_s"].to_numpy(dtype=float)
        vv = vv[np.isfinite(vv)]
        meta["videos"].setdefault(video, {}).update({
            "motion_mag_per_s_median": float(np.median(vv)) if len(vv) else None,
            "motion_mag_per_s_p95": float(np.percentile(vv, 95)) if len(vv) else None,
            "n_motion_flagged": int(g["qc_motion_flag"].sum()),
            "motion_z_threshold": float(motion_z_threshold),
            "motion_mag_per_s_min_px_s": float(motion_mag_per_s_min),
        })
    meta["motion_flag_definition"] = (
        "qc_motion_flag = 1 iff per-video robust z of corrected "
        "mag_per_s > motion_z_threshold AND mag_per_s > "
        "motion_mag_per_s_min px/s. Permissive "
        "diagnostic only - NOT a standalone probe-motion detector; "
        "ultrasound tissue motion is non-rigid and pulsatile.")
    meta["motion_support_definition"] = (
        "qc_motion_supported_width_spike = 1 iff qc_width_spike == 1 AND "
        "max qc_motion_z within +/-support_window_s exceeds "
        "support_z_threshold. Covariate link between width QC and "
        "apparent image motion.")
    return out, meta


# --------------------------------------------------------------- figures

def plot_video_qc(df, video, out_dir):
    g = df[df.video == video].sort_values("frame_idx")
    t = g["seconds"].to_numpy()
    w = g[WIDTH_COL].to_numpy(dtype=float)
    spike = g["qc_width_spike"].to_numpy()
    mps = g["qc_motion_mag_per_s"].to_numpy(dtype=float)
    mflag = g["qc_motion_flag"].to_numpy()
    mag = g["qc_motion_mag_px"].to_numpy(dtype=float)
    if "qc_motion_supported_width_spike" in g.columns:
        supported = np.nan_to_num(
            g["qc_motion_supported_width_spike"].to_numpy(dtype=float),
            nan=0.0)
    else:
        supported = np.zeros(len(g))

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(t, w, lw=0.6, color="0.3")
    if spike.any():
        axes[0].scatter(t[spike == 1], w[spike == 1], s=10, c="red",
                        label=f"qc_width_spike (n={int(spike.sum())})",
                        zorder=5)
    if supported.any():
        axes[0].scatter(t[supported == 1], w[supported == 1], s=30,
                        marker="*", c="magenta",
                        label="motion-supported spike "
                              f"(n={int(supported.sum())})", zorder=6)
    # (spike is int8; motion flag may be NaN when motion was skipped)
    axes[0].set_ylabel("width px")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{video} - width QC")

    axes[1].plot(t, g["qc_width_resid_px"], lw=0.5, color="tab:blue")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylabel("resid px")

    axes[2].plot(t, mps, lw=0.5, color="tab:green", label="|shift|/s (px/s)")
    mf_valid = np.nan_to_num(mflag, nan=0.0)
    if mf_valid.any():
        axes[2].scatter(t[mf_valid == 1], mps[mf_valid == 1], s=10, c="red",
                        label=f"qc_motion_flag (n={int(mf_valid.sum())})",
                        zorder=5)
    axes[2].set_ylabel("motion px/s")
    axes[2].set_xlabel("seconds")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out = out_dir / f"fig_motion_qc_{slugify(video)}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_nitro_zooms(df, out_dir):
    g = df[df.video.str.contains("nitro")].sort_values("frame_idx")
    outs = []
    for tag, t0, t1 in NITRO_ZOOM_WINDOWS_S:
        z = g[(g.seconds >= t0) & (g.seconds <= t1)]
        if z.empty:
            continue
        t = z.seconds.to_numpy()
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        w = z[WIDTH_COL].to_numpy(dtype=float)
        sp = z.qc_width_spike.to_numpy()
        sup = np.nan_to_num(
            z.qc_motion_supported_width_spike.to_numpy(dtype=float), nan=0.0) \
            if "qc_motion_supported_width_spike" in z.columns else None
        axes[0].plot(t, w, lw=0.8, color="0.3")
        if sp.any():
            axes[0].scatter(t[sp == 1], w[sp == 1], s=25, c="red", zorder=5)
        if sup is not None and sup.any():
            axes[0].scatter(t[sup == 1], w[sup == 1], s=60, marker="*",
                            c="magenta", zorder=6,
                            label="motion-supported")
            axes[0].legend(loc="upper right", fontsize=8)
        for f in KNOWN_NITRO_FRAMES:
            tt = z[z.frame_idx == f].seconds
            if len(tt):
                axes[0].axvline(float(tt.iloc[0]), color="orange", lw=0.8,
                                ls="--", alpha=0.7)
        axes[0].set_ylabel("width px")
        axes[0].set_title(f"nitroglycerin zoom {t0:.0f}-{t1:.0f}s "
                          f"(orange = known frames)")
        mps = z.qc_motion_mag_per_s.to_numpy(dtype=float)
        mf = np.nan_to_num(z.qc_motion_flag.to_numpy(dtype=float), nan=0.0)
        axes[1].plot(t, mps, lw=0.8, color="tab:green")
        if mf.any():
            axes[1].scatter(t[mf == 1], mps[mf == 1], s=25, c="red", zorder=5)
        axes[1].set_ylabel("motion px/s")
        axes[1].set_xlabel("seconds")
        fig.tight_layout()
        out = out_dir / f"fig_motion_qc_nitro_{tag}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        outs.append(str(out))
    return outs


# ------------------------------------------------------------- validation

def known_frames_summary(df, out_dir):
    n = df[df.video.str.contains("nitro")].sort_values("frame_idx")
    # immediate neighbours: analysed rows within +/-0.5 s of each target
    rows = []
    for f in KNOWN_NITRO_FRAMES:
        hit = n[n.frame_idx == f]
        if hit.empty:
            continue
        t0 = float(hit.seconds.iloc[0])
        win = n[(n.seconds >= t0 - 0.5) & (n.seconds <= t0 + 0.5)]
        cols = ["frame_idx", "seconds", WIDTH_COL, "qc_width_baseline_px",
                "qc_width_resid_px", "qc_width_jump_px_s", "qc_width_spike",
                "qc_motion_dx_px", "qc_motion_dy_px", "qc_motion_mag_px",
                "qc_motion_mag_per_s", "qc_motion_z", "qc_motion_flag",
                "qc_motion_max_z_local", "qc_motion_max_mag_per_s_local",
                "qc_motion_supported_width_spike",
                "quality_flag"]
        rows.append(win[cols])
    if not rows:
        return None, None
    summ = pd.concat(rows).drop_duplicates("frame_idx").sort_values(
        ["seconds", "frame_idx"])
    # mark target rows
    summ["is_known_target"] = summ.frame_idx.isin(KNOWN_NITRO_FRAMES).astype(int)
    out_csv = out_dir / "nitro_known_frames_motion_qc.csv"
    summ.to_csv(out_csv, index=False)

    # concise printed summary: per target frame, max |resid|, spike count,
    # max motion mag_per_s in its neighbourhood
    brief = []
    for f in KNOWN_NITRO_FRAMES:
        hit = n[n.frame_idx == f]
        if hit.empty:
            continue
        t0 = float(hit.seconds.iloc[0])
        win = n[(n.seconds >= t0 - 0.5) & (n.seconds <= t0 + 0.5)]
        brief.append({
            "target_frame": f,
            "target_seconds": round(t0, 3),
            "n_rows_pm0.5s": int(len(win)),
            "n_width_spikes_pm0.5s": int(win.qc_width_spike.sum()),
            "max_abs_width_resid_px": float(
                win.qc_width_resid_px.abs().max()),
            "max_abs_width_jump_px_s": float(
                win.qc_width_jump_px_s.abs().max()),
            "max_motion_mag_px": float(win.qc_motion_mag_px.max()),
            "max_motion_mag_per_s": float(win.qc_motion_mag_per_s.max()),
            "max_motion_z": float(win.qc_motion_z.max()),
            "n_motion_flagged_pm0.5s": int(win.qc_motion_flag.sum()),
            "n_motion_supported_spikes_pm0.5s": int(
                win.qc_motion_supported_width_spike.sum()),
            "max_local_motion_z": float(win.qc_motion_max_z_local.max()),
            "width_at_target_px": float(hit[WIDTH_COL].iloc[0]),
            "spike_at_target": int(hit.qc_width_spike.iloc[0]),
            "motion_supported_at_target": int(
                hit.qc_motion_supported_width_spike.iloc[0]),
        })
    bdf = pd.DataFrame(brief)
    return str(out_csv), bdf


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consensus", default=str(DEFAULT_CONSENSUS))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--prompt-config", default=str(DEFAULT_PROMPT))
    ap.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT)
    ap.add_argument("--output-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--baseline-half-window-s", type=float, default=0.4,
                    help="half-width of rolling-median baseline (~0.8 s total)")
    ap.add_argument("--spike-sigma-mult", type=float, default=3.0)
    ap.add_argument("--spike-min-resid-px", type=float, default=2.5)
    ap.add_argument("--spike-max-duration-s", type=float, default=0.6,
                    help="max run duration eligible as an isolated spike")
    ap.add_argument("--motion-z-threshold", type=float, default=5.0)
    ap.add_argument("--motion-mag-per-s-min", type=float, default=1.5,
                    help="absolute floor (px/s) for the permissive "
                         "qc_motion_flag; NOT a standalone detector")
    ap.add_argument("--motion-support-z", type=float, default=8.0,
                    help="local max motion z required to mark a width spike "
                         "as motion-supported")
    ap.add_argument("--motion-support-window-s", type=float, default=0.25,
                    help="neighbourhood half-width (s) for motion support")
    ap.add_argument("--skip-motion", action="store_true",
                    help="width QC only (no video decoding)")
    ap.add_argument("--videos", default="",
                    help="comma-separated substrings; only process matching videos")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading consensus: {args.consensus}")
    df = pd.read_csv(args.consensus)
    print(f"  {len(df)} rows, {df.video.nunique()} videos")
    if args.videos:
        subs = [s for s in args.videos.split(",") if s]
        df = df[df.video.apply(lambda v: any(s in v for s in subs))].copy()
        print(f"  --videos filter -> {len(df)} rows, "
              f"{df.video.nunique()} videos")

    manifest = pd.read_csv(args.manifest)

    # ---- width diagnostics -------------------------------------------
    print("Adding width diagnostics...")
    wparams = add_width_diagnostics(
        df,
        baseline_half_window_s=args.baseline_half_window_s,
        spike_sigma_mult=args.spike_sigma_mult,
        spike_min_resid_px=args.spike_min_resid_px,
        spike_max_duration_s=args.spike_max_duration_s)
    for v, p in wparams.items():
        print(f"  {v}: {p['n_width_spikes']} spikes / {p['n_analysed_rows']} rows "
              f"(thr={p['spike_resid_threshold_px']:.2f}px, "
              f"win={p['baseline_window_rows']} rows)")

    # ---- motion diagnostics -------------------------------------------
    motion_meta = {"videos": {}, "subregion": {}}
    if not args.skip_motion:
        print("Estimating probe motion (phase correlation, "
              "self-bias corrected)...")
        df, motion_meta = add_motion_columns(
            df, manifest, args.prompt_config, args.source_root,
            motion_z_threshold=args.motion_z_threshold,
            motion_mag_per_s_min=args.motion_mag_per_s_min,
            support_z_threshold=args.motion_support_z,
            support_window_s=args.motion_support_window_s)
    else:
        for c in ("qc_motion_dx_px", "qc_motion_dy_px", "qc_motion_mag_px",
                  "qc_motion_dt_frames", "qc_motion_dt_s",
                  "qc_motion_mag_per_s", "qc_motion_response",
                  "qc_motion_z", "qc_motion_flag",
                  "qc_motion_max_z_local", "qc_motion_max_mag_per_s_local",
                  "qc_motion_supported_width_spike"):
            df[c] = np.nan

    # ---- write merged CSV ----------------------------------------------
    out_csv = out_dir / "wall_echo_axis_fullvideo_motion_qc.csv.gz"
    df.to_csv(out_csv, index=False, compression="gzip")
    print(f"Wrote {out_csv} ({len(df)} rows, {len(df.columns)} cols)")

    # ---- figures --------------------------------------------------------
    print("Writing figures...")
    figs = []
    for video in sorted(df.video.unique()):
        figs.append(str(plot_video_qc(df, video, out_dir)))
        print(f"  fig for {video}")
    if df.video.str.contains("nitro").any():
        figs.extend(plot_nitro_zooms(df, out_dir))

    # ---- validation summary --------------------------------------------
    print("Known-frame validation (nitroglycerin)...")
    summary_csv, brief = known_frames_summary(df, out_dir)
    if brief is not None:
        print(brief.to_string(index=False))

    # ---- metadata -------------------------------------------------------
    meta = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t_start, 1),
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "consensus": args.consensus,
            "manifest": args.manifest,
            "prompt_config": args.prompt_config,
            "source_root": args.source_root,
        },
        "params": {
            "baseline_half_window_s": args.baseline_half_window_s,
            "baseline_method": "centred rolling median on analysed-row "
                               "positions; window rows = round(0.8s / "
                               "median analysed dt), odd, capped 151",
            "spike_sigma_mult": args.spike_sigma_mult,
            "spike_min_resid_px": args.spike_min_resid_px,
            "spike_max_duration_s": args.spike_max_duration_s,
            "motion_z_threshold": args.motion_z_threshold,
            "motion_mag_per_s_min": args.motion_mag_per_s_min,
            "motion_support_z": args.motion_support_z,
            "motion_support_window_s": args.motion_support_window_s,
            "motion_method": "cv2.phaseCorrelate on grayscale high-passed "
                             "Hann-windowed subregion between consecutive "
                             "analysed frames; videos decoded once; "
                             "per-video self-bias (phaseCorrelate(patch,"
                             "patch) on first patch) subtracted from all "
                             "shifts - see motion_diagnostics.*."
                             "phase_correlate_self_bias_px",
            "skip_motion": bool(args.skip_motion),
        },
        "width_diagnostics": wparams,
        "motion_diagnostics": motion_meta,
        "outputs": {
            "csv": str(out_csv),
            "figures": figs,
            "known_frames_csv": summary_csv,
        },
        "caveats": [
            "Diagnostic columns only; measured widths and quality_flag are "
            "unchanged. Nothing was deleted or corrected.",
            "qc_width_spike flags only short (<= spike_max_duration_s) "
            "isolated excursions that revert; sustained physiological or "
            "tracking changes are intentionally not flagged.",
            "Phase correlation on non-rigid pulsatile ultrasound is noisy; "
            "qc_motion_* is a covariate for interpreting width spikes, not "
            "a measurement of true probe motion. cv2.phaseCorrelate(p,p) "
            "has a nonzero self-bias on some patch shapes (0.5 px observed "
            "on nitroglycerin); it is estimated once per video from the "
            "first patch and subtracted - residual bias may remain.",
            "qc_motion_flag is permissive (robust z>thr AND >floor px/s); "
            "it will also fire on genuine pulsatile motion. The primary QC "
            "signal is qc_width_spike; "
            "qc_motion_supported_width_spike is only an explanatory "
            "covariate linking spikes to local motion outliers.",
            "Baseline uses analysed-row positions (near-uniform spacing); "
            "locally denser target-frame insertions have negligible effect.",
        ],
    }
    meta_path = out_dir / "motion_qc_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {meta_path}")
    print(f"Total runtime: {meta['runtime_seconds']:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
