#!/usr/bin/env python3
"""Visual review pack of "weird" frames with exact algorithm overlays.

For each of the 23 full-video wall-tracking outputs this script selects a
small set of interesting/extreme frames (regime jumps, motion spikes,
low-evidence/fallback frames, width extremes, weak-echo frames, audit cases)
and renders the EXACT stored per-q wall tracks from the q-time NPZ matrices
on top of the decoded video crop.

Outputs (default: modern_prototype/results/batch_wall_echo/weird_frame_review/):
  - weird_frame_review_index.html      static review page (relative links)
  - fig_weird_frames_<video>.png       contact sheet per video (2x4)
  - panels/<video>__<nn>_<case>.png    individual panel PNGs
  - weird_frame_selection.csv          why each panel was selected
  - weird_frame_review_metadata.json   semantics / inputs / caveats

Overlay semantics:
  faint white lines  = q transects (analysis lines across the vessel)
  yellow markers     = near-wall tracked positions (one per q)
  magenta markers    = far-wall tracked positions (one per q)
  'x' marker         = fallback / interpolated position for that q
  'o' marker         = direct (non-fallback) tracked position

Panels show the RAW tracked algorithm output, NOT manual annotations.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent  # repo root
MP = REPO / "modern_prototype"
sys.path.insert(0, str(MP))
import run_wall_echo_axis_surface as axs  # noqa: E402

CONS_CSV = MP / "results/batch_wall_echo/axis_fullvideo/wall_echo_axis_fullvideo_consensus.csv.gz"
QTIME_DIR = MP / "results/batch_wall_echo/axis_fullvideo/qtime_matrices"
SETUP_JSON = MP / "batch_scaling/wall_echo_setup_batch.json"
PROMPT_JSON = MP / "batch_scaling/prompt_config_batch.json"
GUIDES_JSON = MP / "batch_scaling/axis_guides_batch.json"
MANIFEST_CSV = MP / "batch_scaling/experiment_manifest_batch.csv"
SUMMARY_CSV = MP / "results/batch_wall_echo/optimization_audit/optimization_audit_video_summary.csv"
CASES_CSV = MP / "results/batch_wall_echo/optimization_audit/optimization_audit_review_cases.csv"

DEFAULT_VIDEO_ROOTS = [
    "./videos",
    "./videos",
]

# consensus columns we actually need
CONS_USECOLS = [
    "video", "frame_idx", "seconds", "detected", "quality_flag",
    "surface_weighted_width_px", "surface_median_width_px", "evidence_fraction",
    "n_fallback_q", "n_near_fallback", "n_far_fallback",
    "mean_min_wall_score", "mean_near_score", "mean_far_score", "n_q_nonfallback",
]


def slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))[:80]


def nearest_idx(times, t):
    """Index of row with seconds closest to t."""
    j = int(np.argmin(np.abs(times - t)))
    return j


def pick_at_time(df, times, t, taken, dedup_s):
    """Nearest row to time t that is not within dedup_s of an already-taken time."""
    order = np.argsort(np.abs(times - t))
    for j in order[:200]:
        if all(abs(times[j] - tt) >= dedup_s for tt in taken):
            return int(j)
    return None


def smooth_width(df):
    """Rolling-median smoothed width (~10 s window) for jump/spike detection."""
    w = df["surface_weighted_width_px"].astype(float).values
    sec = df["seconds"].values
    dt = float(np.median(np.diff(sec))) if len(sec) > 2 else 0.05
    win = max(5, int(round(10.0 / max(dt, 1e-3))))
    if win % 2 == 0:
        win += 1
    s = pd.Series(w)
    return s.rolling(win, center=True, min_periods=max(3, win // 3)).median().values


def select_panels(dfv, audit_cases_v, max_panels, dedup_s, pair_offset_s):
    """Return list of dicts: {row_idx, case_type, role, note, audit_case_id}."""
    times = dfv["seconds"].values
    width = dfv["surface_weighted_width_px"].astype(float).values
    evid = dfv["evidence_fraction"].astype(float).values
    score = dfv["mean_min_wall_score"].astype(float).values
    good = np.isfinite(width) & (dfv["detected"].values == True)  # noqa: E712
    taken = []  # seconds already used
    picks = []

    def add(j, case_type, role, note="", audit_case_id=""):
        if j is None or j < 0 or j >= len(dfv):
            return False
        if not np.isfinite(width[j]):
            return False
        t = float(times[j])
        if any(abs(t - tt) < dedup_s for tt in taken):
            return False
        taken.append(t)
        picks.append({
            "row_idx": int(j), "case_type": case_type, "role": role,
            "note": note, "audit_case_id": audit_case_id,
        })
        return True

    sm = smooth_width(dfv)
    half = max(3, int(round(3.0 / max(np.median(np.diff(times)), 1e-3))))

    # --- 1. largest sustained width jump (branch/regime switch) ---
    best_i, best_d = None, 0.0
    valid = np.isfinite(sm)
    for i in range(half, len(sm) - half):
        if not (valid[i - half] and valid[i + half]):
            continue
        d = abs(sm[i + half] - sm[i - half])
        if np.isfinite(d) and d > best_d:
            best_d, best_i = d, i
    if best_i is not None and best_d > 0:
        t_jump = float(times[best_i])
        j_pre = pick_at_time(dfv, times, t_jump - pair_offset_s, taken, dedup_s)
        j_post = pick_at_time(dfv, times, t_jump + pair_offset_s, taken, dedup_s)
        note = f"largest sustained width jump ~{best_d:.1f}px over ~{2*half*0.05:.0f}s window"
        if add(j_pre, "regime_jump", "pre_jump", note):
            pass
        if add(j_post, "regime_jump", "post_jump", note):
            pass
        # fallback: if dedup ate one side, force the other at exact jump time
        if not any(p["case_type"] == "regime_jump" for p in picks):
            j = nearest_idx(times, t_jump)
            add(j, "regime_jump", "jump_mid", note)

    # --- 2. motion-supported width spike + clean reference ---
    dev = width - sm
    dev_g = np.where(good & np.isfinite(dev), dev, -np.inf)
    si = int(np.argmax(dev_g))
    if np.isfinite(dev_g[si]):
        t_sp = float(times[si])
        # nearest cleaner reference within +-15 s (min |dev|)
        lo, hi = np.searchsorted(times, t_sp - 15), np.searchsorted(times, t_sp + 15)
        ref_j, ref_d = None, np.inf
        for j in range(max(0, lo), min(len(dfv), hi)):
            if j == si or not good[j] or not np.isfinite(dev[j]):
                continue
            if abs(dev[j]) < ref_d:
                ref_d, ref_j = abs(dev[j]), j
        add(si, "width_spike", "spike",
            f"width {width[si]:.1f}px vs local median {sm[si]:.1f}px (dev {dev[si]:+.1f}px)")
        if ref_j is not None:
            add(ref_j, "width_spike", "spike_reference",
                f"cleaner reference ~{abs(times[ref_j]-t_sp):.1f}s away (dev {dev[ref_j]:+.1f}px)")

    # --- 3. low-evidence / fallback-heavy frame + nearby high-evidence ref ---
    ev_g = np.where(good & np.isfinite(evid), evid, np.inf)
    li = int(np.argmin(ev_g))
    if np.isfinite(ev_g[li]):
        t_lo = float(times[li])
        med_ev = float(np.nanmedian(evid[good])) if good.any() else 0.5
        lo, hi = np.searchsorted(times, t_lo - 15), np.searchsorted(times, t_lo + 15)
        ref_j, ref_e = None, -np.inf
        for j in range(max(0, lo), min(len(dfv), hi)):
            if j == li or not good[j] or not np.isfinite(evid[j]):
                continue
            if evid[j] > ref_e:
                ref_e, ref_j = evid[j], j
        add(li, "low_evidence", "low_evidence",
            f"evidence_fraction={evid[li]:.3f}, fallback_q={int(dfv['n_fallback_q'].iat[li]) if 'n_fallback_q' in dfv else 'NA'}")
        if ref_j is not None and ref_e >= med_ev * 0.8:
            add(ref_j, "low_evidence", "low_evidence_reference",
                f"higher-evidence reference {ref_e:.2f} vs {evid[li]:.2f}")

    # --- 4. widest / narrowest plausible frames ---
    w_g = np.where(good & np.isfinite(width), width, np.nan)
    # plausible = evidence not terrible
    plaus = good & np.isfinite(width) & np.isfinite(evid) & (evid >= np.nanmedian(evid[good]) * 0.5 if good.any() else True)
    wp = np.where(plaus, width, np.nan)
    wi = int(np.nanargmax(wp)) if np.isfinite(wp).any() else None
    ni = int(np.nanargmin(wp)) if np.isfinite(wp).any() else None
    if wi is not None:
        add(wi, "widest", "widest", f"width={width[wi]:.1f}px")
    if ni is not None:
        add(ni, "narrowest", "narrowest", f"width={width[ni]:.1f}px")

    # --- 5. weak-echo / noise-like frame (min wall score) ---
    sc_g = np.where(good & np.isfinite(score), score, np.inf)
    qi = int(np.argmin(sc_g))
    if np.isfinite(sc_g[qi]):
        add(qi, "weak_echo", "weak_echo",
            f"mean_min_wall_score={score[qi]:.2f} (low echo confidence)")

    # --- 6. representative good/reference frame ---
    if good.any():
        # high evidence, width near median
        medw = float(np.nanmedian(w_g))
        cand = np.where(good & np.isfinite(evid) & np.isfinite(width))[0]
        if len(cand):
            score_rank = evid[cand] - 0.05 * np.abs(width[cand] - medw)
            gi = int(cand[int(np.argmax(score_rank))])
            add(gi, "reference_good", "reference_good",
                f"high evidence={evid[gi]:.2f}, width near median")

    # --- 7. audit cases (steps get pre/post pairs; others sampled in interval) ---
    if audit_cases_v is not None and len(audit_cases_v):
        steps = audit_cases_v[audit_cases_v["case_type"] == "sustained_width_step"]
        for _, case in steps.head(2).iterrows():
            if len(picks) >= max_panels:
                break
            t = case.get("time_s")
            if not np.isfinite(t):
                a, b = case.get("interval_start_s"), case.get("interval_end_s")
                if np.isfinite(a) and np.isfinite(b):
                    t = 0.5 * (a + b)
            if not np.isfinite(t):
                continue
            cid = str(case.get("case_id", ""))
            add(pick_at_time(dfv, times, t - pair_offset_s, taken, dedup_s),
                "sustained_width_step", "pre_step", "audit case", cid)
            add(pick_at_time(dfv, times, t + pair_offset_s, taken, dedup_s),
                "sustained_width_step", "post_step", "audit case", cid)

        skip = {"sustained_width_step"}
        others = audit_cases_v[~audit_cases_v["case_type"].isin(skip)]
        sev_rank = {"high": 0, "medium": 1, "low": 2}
        others = others.assign(_r=others["severity"].map(sev_rank).fillna(3))
        others = others.sort_values(["_r", "case_type"])
        for _, case in others.iterrows():
            if len(picks) >= max_panels:
                break
            t = case.get("time_s")
            if not np.isfinite(t):
                a, b = case.get("interval_start_s"), case.get("interval_end_s")
                if np.isfinite(a) and np.isfinite(b):
                    # sample 1/3 and 2/3 points of interval
                    for frac in (0.33, 0.66):
                        if len(picks) >= max_panels:
                            break
                        tt = a + frac * (b - a)
                        cid = str(case.get("case_id", ""))
                        ct = str(case.get("case_type", "audit"))
                        add(pick_at_time(dfv, times, tt, taken, dedup_s),
                            f"audit_{ct}", "audit_case",
                            f"audit {ct} interval", cid)
                    continue
            cid = str(case.get("case_id", ""))
            ct = str(case.get("case_type", "audit"))
            add(pick_at_time(dfv, times, float(t), taken, dedup_s),
                f"audit_{ct}", "audit_case", "audit case", cid)

    # trim to budget, preserving order
    picks = picks[:max_panels]
    return picks


def _videos_dict(obj):
    """Normalise a JSON 'videos' field (list or dict) to {video: entry}."""
    vids = obj.get("videos", obj)
    if isinstance(vids, dict):
        return vids
    return {v.get("video", i): v for i, v in enumerate(vids)}


def load_static_inputs(mp):
    setups = _videos_dict(json.load(open(SETUP_JSON)))
    prompts = _videos_dict(json.load(open(PROMPT_JSON)))
    try:
        guides_raw = json.load(open(GUIDES_JSON))["videos"]
        guides = {}
        items = guides_raw.items() if isinstance(guides_raw, dict) else \
            [(v.get("video"), v) for v in guides_raw]
        for k, v in items:
            sel = v.get("selected", {}) if isinstance(v, dict) else {}
            guides[k] = {"selected": sel}
    except Exception:
        guides = {}
    manifest = pd.read_csv(MANIFEST_CSV)
    rel = {}
    for _, r in manifest.iterrows():
        rel.setdefault(r["video"], r["video_relpath"])
    summary = pd.read_csv(SUMMARY_CSV) if SUMMARY_CSV.exists() else pd.DataFrame()
    cases = pd.read_csv(CASES_CSV, low_memory=False) if CASES_CSV.exists() else pd.DataFrame()
    return setups, prompts, guides, rel, summary, cases


def build_overlay_geometry(setup, guides, video):
    slope = 0.0
    g = guides.get(video)
    if g:
        try:
            slope = float(g["selected"].get("applied_slope") or 0.0)
        except Exception:
            slope = 0.0
    cfg, geom = axs.corrected_axis_geometry(setup, slope)
    return cfg, geom


def draw_overlay(ax, crop_rgb, z, geom, cfg, row_info):
    """Draw crop + exact per-q wall tracks on matplotlib axes."""
    ax.imshow(crop_rgb)
    h, w = crop_rgb.shape[:2]
    zi = row_info.get("z_row")
    has_z = zi is not None and z is not None
    if has_z:
        ux, uy = geom["u_rot"]
        vx, vy = geom["v_axis"]
        x1, y1, x2, y2 = cfg["x1"], cfg["y1"], cfg["x2"], cfg["y2"]
        qs = z["q_values"]
        near_pts, far_pts = [], []
        # transect direction in crop pixel coords = corrected endpoint axis
        dx, dy = x2 - x1, y2 - y1
        L = float(np.hypot(dx, dy)) or 1.0
        tx, ty = dx / L, dy / L
        for qi, q in enumerate(qs):
            bx, by = x1 + q * vx, y1 + q * vy
            ax.plot([bx, bx + tx * L], [by, by + ty * L],
                    color="white", alpha=0.10, lw=0.5, zorder=2)
            for key, col, fb_key in (("near_mid_mat", "yellow", "near_fallback_mat"),
                                     ("far_mid_mat", "magenta", "far_fallback_mat")):
                t = float(z[key][zi, qi])
                if not np.isfinite(t):
                    continue
                fb = int(z[fb_key][zi, qi]) if fb_key in z else 0
                xx, yy = bx + ux * t, by + uy * t
                if key.startswith("near"):
                    near_pts.append((xx, yy, fb))
                else:
                    far_pts.append((xx, yy, fb))
        for pts, col in ((near_pts, "yellow"), (far_pts, "magenta")):
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=col, alpha=0.55, lw=1.2, zorder=4)
            for xx, yy, fb in pts:
                ax.scatter([xx], [yy], s=22, c=col,
                           marker="x" if fb else "o",
                           linewidths=1.4 if fb else 0.8,
                           edgecolors=None if fb else col,
                           zorder=5)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def panel_title(info):
    parts = [info["case_type"], f"t={info['seconds']:.1f}s",
             f"f={int(info['frame_idx'])}"]
    if np.isfinite(info.get("width", np.nan)):
        parts.append(f"w={info['width']:.1f}px")
    if np.isfinite(info.get("evidence", np.nan)):
        parts.append(f"ev={info['evidence']:.2f}")
    if info.get("quality_flag"):
        parts.append(str(info["quality_flag"]))
    if info.get("n_fallback") not in (None, "", 0):
        parts.append(f"fb={info['n_fallback']}")
    return " | ".join(parts)


def render_panel_figure(crop_rgb, z, geom, cfg, info, video, out_path, title_extra=""):
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    draw_overlay(ax, crop_rgb, z, geom, cfg, info)
    ttl = panel_title(info)
    if title_extra:
        ttl = f"{video} :: {title_extra}\n{ttl}"
    else:
        ttl = f"{video} :: {ttl}"
    ax.set_title(ttl, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(MP / "results/batch_wall_echo/weird_frame_review"))
    ap.add_argument("--consensus", default=str(CONS_CSV), help="full-video consensus CSV/CSV.GZ")
    ap.add_argument("--qtime-dir", default=str(QTIME_DIR), help="directory containing *_qtime_mats.npz")
    ap.add_argument("--setup-json", default=str(SETUP_JSON), help="crop-space wall setup JSON")
    ap.add_argument("--prompt-config", default=str(PROMPT_JSON), help="prompt/crop config JSON")
    ap.add_argument("--axis-guides", default=str(GUIDES_JSON), help="axis guides JSON")
    ap.add_argument("--manifest", default=str(MANIFEST_CSV), help="experiment manifest CSV")
    ap.add_argument("--audit-summary", default=str(SUMMARY_CSV), help="optimization audit video summary CSV")
    ap.add_argument("--audit-cases", default=str(CASES_CSV), help="optimization audit review cases CSV")
    ap.add_argument("--video-root", default=None,
                    help="root containing manifest video_relpath dirs "
                         f"(default: first existing of {DEFAULT_VIDEO_ROOTS})")
    ap.add_argument("--max-panels", type=int, default=11)
    ap.add_argument("--dedup-s", type=float, default=1.0)
    ap.add_argument("--pair-offset-s", type=float, default=4.0)
    ap.add_argument("--videos", nargs="*", default=None, help="subset of video names")
    args = ap.parse_args()

    globals()["CONS_CSV"] = Path(args.consensus)
    globals()["QTIME_DIR"] = Path(args.qtime_dir)
    globals()["SETUP_JSON"] = Path(args.setup_json)
    globals()["PROMPT_JSON"] = Path(args.prompt_config)
    globals()["GUIDES_JSON"] = Path(args.axis_guides)
    globals()["MANIFEST_CSV"] = Path(args.manifest)
    globals()["SUMMARY_CSV"] = Path(args.audit_summary)
    globals()["CASES_CSV"] = Path(args.audit_cases)

    out_dir = Path(args.out_dir)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    video_root = args.video_root
    if video_root is None:
        for r in DEFAULT_VIDEO_ROOTS:
            if Path(r).exists():
                video_root = r
                break
        else:
            video_root = DEFAULT_VIDEO_ROOTS[0]
    video_root = Path(video_root)

    setups, prompts, guides, relpaths, summary, cases = load_static_inputs(MP)

    # consensus data
    cons = pd.read_csv(CONS_CSV, low_memory=False)
    for col in ("surface_weighted_width_px", "evidence_fraction", "mean_min_wall_score"):
        if col in cons:
            cons[col] = pd.to_numeric(cons[col], errors="coerce")

    # videos = those with q-time matrices
    npz_files = sorted(QTIME_DIR.glob("*_qtime_mats.npz"))
    videos = [p.name[: -len("_qtime_mats.npz")] for p in npz_files]
    if args.videos:
        wanted = set(args.videos)
        videos = [v for v in videos if v in wanted]
    print(f"{len(videos)} videos with q-time matrices")

    sum_by_vid = {r["video"]: r for _, r in summary.iterrows()} if len(summary) else {}
    cases_by_vid = {v: g for v, g in cases.groupby("video")} if len(cases) else {}

    selection_rows = []
    html_sections = []
    missing_report = []

    for video in videos:
        print(f"=== {video}")
        dfv = cons[cons["video"] == video].sort_values("seconds").reset_index(drop=True)
        if dfv.empty:
            missing_report.append((video, "no consensus rows"))
            continue

        audit_cases_v = cases_by_vid.get(video)
        picks = select_panels(dfv, audit_cases_v, args.max_panels, args.dedup_s, args.pair_offset_s)
        if not picks:
            missing_report.append((video, "no panels selected"))

        # static inputs
        geom = cfg = None
        crop_par = None
        vid_path = None
        try:
            setup = setups[video]
            cfg, geom = build_overlay_geometry(setup, guides, video)
        except Exception as e:
            missing_report.append((video, f"geometry failed: {e}"))
        try:
            pr = prompts[video]
            crop_par = tuple(int(x) for x in pr["crop_xywh"])
        except Exception as e:
            missing_report.append((video, f"prompt missing: {e}"))
        try:
            rel = relpaths.get(video)
            if rel:
                vid_path = video_root / rel
                if not vid_path.exists():
                    missing_report.append((video, f"video file missing: {vid_path}"))
                    vid_path = None
        except Exception as e:
            missing_report.append((video, f"manifest lookup failed: {e}"))

        # q-time matrices
        z = None
        try:
            zpath = QTIME_DIR / f"{video}_qtime_mats.npz"
            z = np.load(zpath)
        except Exception as e:
            missing_report.append((video, f"npz load failed: {e}"))

        # open video once
        cap = None
        if vid_path is not None:
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                missing_report.append((video, "cv2 could not open video"))
                cap = None

        frame_cache = {}

        def get_crop(frame_idx):
            fi = int(frame_idx)
            if fi in frame_cache:
                return frame_cache[fi]
            crop = None
            if cap is not None and crop_par is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap.read()
                if ok:
                    cx, cy, cw, ch = crop_par
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    crop = rgb[cy:cy + ch, cx:cx + cw]
            frame_cache[fi] = crop
            return crop

        panel_infos = []
        panel_crops = []
        for pi, pick in enumerate(picks, 1):
            r = dfv.iloc[pick["row_idx"]]
            fi = int(r["frame_idx"])
            sec = float(r["seconds"])
            # z row matching this frame
            zrow = None
            if z is not None and "frame_idx" in z:
                hits = np.where(z["frame_idx"] == fi)[0]
                if len(hits):
                    zrow = int(hits[0])
            nfb = r.get("n_fallback_q", "")
            info = {
                "case_type": pick["case_type"], "role": pick["role"],
                "seconds": sec, "frame_idx": fi,
                "width": float(r["surface_weighted_width_px"]) if pd.notna(r["surface_weighted_width_px"]) else np.nan,
                "evidence": float(r["evidence_fraction"]) if pd.notna(r.get("evidence_fraction")) else np.nan,
                "quality_flag": str(r.get("quality_flag", "")),
                "n_fallback": "" if pd.isna(nfb) else int(nfb),
                "z_row": zrow,
                "note": pick["note"], "audit_case_id": pick["audit_case_id"],
            }
            crop = get_crop(fi)
            panel_crops.append(crop)
            base = f"{slug(video)}__p{pi:02d}_{slug(pick['case_type'])}_{pick['role']}"
            panel_png = panels_dir / f"{base}.png"
            contact_ax_info = dict(info)
            if crop is None:
                # placeholder figure
                fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
                ax.text(0.5, 0.5, f"NO FRAME\nvideo={video}\nframe={fi} t={sec:.1f}s\n"
                                f"(decode/crop unavailable)", ha="center", va="center",
                        fontsize=9, transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                fig.tight_layout()
                fig.savefig(panel_png)
                plt.close(fig)
                contact_ax_info["placeholder"] = True
            else:
                try:
                    render_panel_figure(crop, z, geom, cfg, contact_ax_info, video, panel_png)
                except Exception as e:
                    missing_report.append((video, f"panel render failed p{pi}: {e}"))
                    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
                    ax.imshow(crop)
                    ax.set_title(f"{video} render error: {e}", fontsize=8)
                    ax.set_xticks([]); ax.set_yticks([])
                    fig.tight_layout()
                    fig.savefig(panel_png)
                    plt.close(fig)
            panel_infos.append({"png": f"panels/{panel_png.name}", "info": info})

            selection_rows.append({
                "video": video, "panel": pi, "case_type": pick["case_type"],
                "role": pick["role"], "frame_idx": fi, "seconds": round(sec, 3),
                "width_px": info["width"], "evidence_fraction": info["evidence"],
                "quality_flag": info["quality_flag"], "n_fallback_q": info["n_fallback"],
                "mean_min_wall_score": float(r.get("mean_min_wall_score", np.nan)) if pd.notna(r.get("mean_min_wall_score", np.nan)) else "",
                "related_audit_case": pick["audit_case_id"],
                "selection_note": pick["note"],
                "paired_role": pick["role"],
                "panel_png": f"panels/{panel_png.name}",
            })

        if cap is not None:
            cap.release()

        # ---- contact sheet ----
        n = len(panel_infos)
        ncol = 4
        nrow = int(math.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 4.4 * nrow + 0.6), dpi=110)
        axes = np.atleast_1d(axes).ravel()
        for k, ax in enumerate(axes):
            if k >= n:
                ax.axis("off")
                continue
            pi = panel_infos[k]
            info = pi["info"]
            crop = panel_crops[k]
            info2 = dict(info)
            if crop is not None:
                try:
                    draw_overlay(ax, crop, z, geom, cfg, info2)
                except Exception:
                    ax.imshow(crop); ax.set_xticks([]); ax.set_yticks([])
            else:
                ax.text(0.5, 0.5, "NO FRAME", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(panel_title(info), fontsize=7)
        # suptitle with audit reasons
        sr = sum_by_vid.get(video)
        reasons = ""
        if sr is not None and isinstance(sr.get("primary_audit_reasons"), str):
            reasons = sr["primary_audit_reasons"][:220]
        tier = sr.get("audit_priority_tier", "") if sr is not None else ""
        score = sr.get("audit_priority_score", "") if sr is not None else ""
        fig.suptitle(f"{video}  [tier={tier} score={score}]  audit: {reasons}\n"
                     f"RAW TRACKED OUTPUT (not manual annotations) — yellow=near wall, "
                     f"magenta=far wall, x=fallback, faint white=q transects",
                     fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        sheet_path = out_dir / f"fig_weird_frames_{slug(video)}.png"
        fig.savefig(sheet_path)
        plt.close(fig)

        # ---- HTML section ----
        links = " ".join(
            f'<a href="{pi["png"]}">{html_escape(pi["info"]["case_type"])} '
            f'p{k+1} t={pi["info"]["seconds"]:.1f}s</a>'
            for k, pi in enumerate(panel_infos)
        )
        html_sections.append(f"""
<h2>{html_escape(video)} <small>tier={html_escape(str(tier))} score={html_escape(str(score))}</small></h2>
<p class="reasons">{html_escape(reasons)}</p>
<p><a href="{sheet_path.name}"><img src="{sheet_path.name}" loading="lazy"></a></p>
<p class="panels">Panels: {links}</p>
""")

    # ---- selection CSV ----
    sel_df = pd.DataFrame(selection_rows)
    sel_csv = out_dir / "weird_frame_selection.csv"
    sel_df.to_csv(sel_csv, index=False)

    # ---- metadata JSON ----
    meta = {
        "purpose": "User visual review of weird/extreme frames with exact algorithm overlays. Panels are review examples, NOT truth labels.",
        "overlay_semantics": {
            "faint_white_lines": "q transects (rotated analysis lines across the vessel)",
            "yellow_markers": "near wall tracked midpoint per q position",
            "magenta_markers": "far wall tracked midpoint per q position",
            "x_marker": "fallback/interpolated position for that q",
            "o_marker": "direct tracked position for that q",
            "connecting_lines": "wall track polyline across q positions",
        },
        "data_provenance": "Exact full-video per-q tracks from qtime_matrices NPZ "
                           "(near_mid_mat/far_mid_mat + fallback flags), geometry from "
                           "corrected_axis_geometry(setup, applied_slope). NOT the older "
                           "local re-solve approximation.",
        "inputs": {
            "consensus": str(CONS_CSV),
            "qtime_dir": str(QTIME_DIR),
            "setup": str(SETUP_JSON),
            "prompt": str(PROMPT_JSON),
            "guides": str(GUIDES_JSON),
            "manifest": str(MANIFEST_CSV),
            "audit_summary": str(SUMMARY_CSV),
            "audit_cases": str(CASES_CSV),
            "video_root": str(video_root),
        },
        "selection_logic": [
            "regime_jump: largest sustained change in ~10 s rolling-median width; pre/post frames at +/-pair_offset_s",
            "sustained_width_step: paired frames around audit-case step times",
            "width_spike: max positive deviation of raw width from rolling median + nearby clean reference",
            "low_evidence: min evidence_fraction frame + nearby higher-evidence reference",
            "widest/narrowest: width extremes among plausible (detected, median-ish evidence) frames",
            "weak_echo: min mean_min_wall_score frame (noise-like)",
            "reference_good: high-evidence near-median-width frame",
            "audit_*: remaining audit review cases sampled within their intervals",
            f"dedup: frames closer than {args.dedup_s}s to an already-selected frame are skipped",
        ],
        "parameters": {"max_panels": args.max_panels, "dedup_s": args.dedup_s,
                       "pair_offset_s": args.pair_offset_s},
        "videos_processed": len(videos),
        "panels_total": len(selection_rows),
        "missing_or_issues": missing_report,
        "caveats": [
            "Crop coordinates come from prompt_config_batch.json; overlays are drawn in crop pixel space.",
            "Fallback 'x' markers indicate interpolated/fallback q positions, not necessarily wrong walls.",
            "Videos are decoded at stored frame_idx; sparse sampling (~0.05 s stride) means exact pulse phase is not guaranteed.",
            "Width values are surface_weighted_width_px from the consensus table, in cropped pixel units.",
        ],
    }
    (out_dir / "weird_frame_review_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")

    # ---- HTML index ----
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Weird-frame review — batch wall echo</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1500px;margin:20px auto;padding:0 16px;background:#fafafa}}
h1{{font-size:1.4em}} h2{{font-size:1.05em;margin-top:2em;border-top:2px solid #ccc;padding-top:.5em}}
img{{max-width:100%;border:1px solid #999;background:#fff}}
.reasons{{color:#555;font-size:.85em}}
.panels{{font-size:.8em}} .panels a{{margin-right:.8em;white-space:nowrap}}
.legend{{background:#fff;border:1px solid #ccc;padding:10px 14px;border-radius:6px}}
.small{{color:#777;font-size:.8em}}
</style></head><body>
<h1>Weird-frame visual review — batch wall-echo tracking</h1>
<div class="legend">
<b>How to read the overlays</b> (raw tracked algorithm output, <b>not</b> manual annotations):<br>
• faint white lines = q transects across the vessel<br>
• <span style="color:goldenrod"><b>yellow</b></span> = near wall track &nbsp;
• <span style="color:magenta"><b>magenta</b></span> = far wall track<br>
• <b>x</b> marker = fallback / interpolated q position &nbsp;• <b>o</b> = direct track<br>
• width shown in px is the algorithm's surface-weighted width in crop pixels<br>
Each video has a contact sheet (click to enlarge) plus individual panel PNGs for zooming.
See <a href="weird_frame_selection.csv">weird_frame_selection.csv</a> for per-panel selection reasons
and <a href="weird_frame_review_metadata.json">metadata</a> for details.
These are review examples to judge tracking quality — they are NOT truth labels.
</div>
<p class="small">Generated {pd.Timestamp.now()} — {len(videos)} videos, {len(selection_rows)} panels.</p>
{''.join(html_sections)}
</body></html>"""
    (out_dir / "weird_frame_review_index.html").write_text(html, encoding="utf-8")

    print(f"\nDone. {len(selection_rows)} panels across {len(videos)} videos -> {out_dir}")
    if missing_report:
        print("Issues:")
        for v, m in missing_report:
            print(f"  {v}: {m}")


def html_escape(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


if __name__ == "__main__":
    main()
