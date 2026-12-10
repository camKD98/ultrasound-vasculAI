#!/usr/bin/env python3
"""Compare two search-radius full-video tracking runs on exact overlay frames.

Built for the search-radius experiment on
Day_2_4.46microm_epctcn_20240814112316: renders the EXACT stored per-q wall
tracks from two qtime_matrices NPZ files (original radius vs expanded radius)
on top of the decoded video crop, side by side, at user-identified times plus
control frames. Also writes whole-video width/evidence/fallback summary
statistics comparing the two runs.

Overlay semantics (identical to review_batch_weird_frames.py):
  faint white lines  = q transects (analysis lines across the vessel)
  yellow markers     = near-wall tracked midpoint per q ('x' = fallback)
  magenta markers    = far-wall tracked midpoint per q  ('x' = fallback)

Panels show RAW tracked algorithm output, NOT manual annotations.

Example:
  python modern_prototype/compare_search_radius_overlays.py \
    --video Day_2_4.46microm_epctcn_20240814112316 \
    --orig-dir modern_prototype/results/batch_wall_echo/fullvideo_parts/part2 \
    --new-dir  modern_prototype/results/batch_wall_echo/search_radius_experiment/radius22 \
    --out-dir  modern_prototype/results/batch_wall_echo/search_radius_experiment
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
MP = REPO / "modern_prototype"
sys.path.insert(0, str(MP))
import run_wall_echo_axis_surface as axs  # noqa: E402
from run_wall_echo_axis_fullvideo import load_axis_guides, slugify  # noqa: E402

SETUP_JSON = MP / "batch_scaling/wall_echo_setup_batch.json"
PROMPT_JSON = MP / "batch_scaling/prompt_config_batch.json"
TRACKER_GUIDES_JSON = (MP / "results/batch_wall_echo/axis_guides"
                       / "wall_echo_axis_guides.json")
MANIFEST_CSV = MP / "batch_scaling/experiment_manifest_batch.csv"

DEFAULT_VIDEO_ROOTS = [
    "./videos",
    "./videos",
]


def nearest_row(z, t):
    """Index of the analysed row whose `seconds` is closest to t."""
    return int(np.argmin(np.abs(z["seconds"] - float(t))))


def draw_overlay(ax, crop_rgb, z, geom, cfg, zrow):
    """Identical overlay semantics to review_batch_weird_frames.draw_overlay."""
    ax.imshow(crop_rgb)
    h, w = crop_rgb.shape[:2]
    ux, uy = geom["u_rot"]
    vx, vy = geom["v_axis"]
    x1, y1, x2, y2 = cfg["x1"], cfg["y1"], cfg["x2"], cfg["y2"]
    qs = z["q_values"]
    near_pts, far_pts = [], []
    dx, dy = x2 - x1, y2 - y1
    L = float(np.hypot(dx, dy)) or 1.0
    tx, ty = dx / L, dy / L
    for qi, q in enumerate(qs):
        bx, by = x1 + q * vx, y1 + q * vy
        ax.plot([bx, bx + tx * L], [by, by + ty * L],
                color="white", alpha=0.10, lw=0.5, zorder=2)
        for key, col, fb_key in (("near_mid_mat", "yellow", "near_fallback_mat"),
                                 ("far_mid_mat", "magenta", "far_fallback_mat")):
            t = float(z[key][zrow, qi])
            if not np.isfinite(t):
                continue
            fb = int(z[fb_key][zrow, qi]) if fb_key in z else 0
            xx, yy = bx + ux * t, by + uy * t
            (near_pts if key.startswith("near") else far_pts).append((xx, yy, fb))
    for pts, col in ((near_pts, "yellow"), (far_pts, "magenta")):
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=col, alpha=0.55, lw=1.2, zorder=4)
        for xx, yy, fb in pts:
            ax.scatter([xx], [yy], s=22, c=col, marker="x" if fb else "o",
                       linewidths=1.4 if fb else 0.8,
                       edgecolors=None if fb else col, zorder=5)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def consensus_lookup(cons_csv, video):
    df = pd.read_csv(cons_csv, low_memory=False)
    df = df[df["video"] == video].sort_values("frame_idx").reset_index(drop=True)
    return df.set_index("frame_idx", drop=False)


def frame_stats(dfv):
    """Whole-video summary stats from a consensus dataframe (one video)."""
    out = {
        "n_frames": int(len(dfv)),
        "detected_frac": float(pd.to_numeric(dfv["detected"], errors="coerce").mean()),
        "quality_flag_counts": dfv["quality_flag"].value_counts().to_dict(),
    }
    for col in ("surface_weighted_width_px", "surface_median_width_px",
                "evidence_fraction", "n_fallback_q", "n_near_fallback",
                "n_far_fallback", "mean_min_wall_score", "mean_q_confidence",
                "search_radius_px"):
        if col in dfv:
            v = pd.to_numeric(dfv[col], errors="coerce")
            out[f"{col}_mean"] = float(v.mean())
            out[f"{col}_median"] = float(v.median())
            out[f"{col}_p05"] = float(v.quantile(0.05))
            out[f"{col}_p95"] = float(v.quantile(0.95))
    return out


def matrix_stability_stats(z):
    """Whole-video per-q temporal stability stats from a qtime NPZ.

    Large jumps are not automatically artefacts — rapid vessel motion can be
    real — but fallback snapping and branch hopping usually inflates these
    metrics. They are therefore reported as diagnostics alongside visuals.
    """
    out = {}
    for mat, prefix in (("near_mid_mat", "near"), ("far_mid_mat", "far"),
                        ("width_mat", "width")):
        a = z[mat].astype(float)
        d = np.abs(np.diff(a, axis=0))
        out[f"{prefix}_jump_mean_px"] = float(np.nanmean(d))
        out[f"{prefix}_jump_p95_px"] = float(np.nanpercentile(d, 95))
        out[f"{prefix}_jump_frac_gt4px"] = float(np.nanmean(d > 4))
        out[f"{prefix}_jump_frac_gt8px"] = float(np.nanmean(d > 8))
        med = np.nanmedian(a, axis=1)
        dm = np.abs(np.diff(med))
        out[f"{prefix}_qmedian_jump_frac_gt8px"] = float(np.nanmean(dm > 8))
    for mat, prefix in (("near_fallback_mat", "near"), ("far_fallback_mat", "far")):
        fb = z[mat].astype(bool)
        out[f"{prefix}_fallback_frac"] = float(np.mean(fb))
        out[f"{prefix}_fallback_transition_frac"] = float(np.mean(fb[1:] != fb[:-1]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--orig-dir", required=True,
                    help="tracker output dir of the ORIGINAL radius run "
                         "(contains qtime_matrices/ + consensus csv)")
    ap.add_argument("--new-dir", required=True,
                    help="tracker output dir of the EXPANDED radius run")
    ap.add_argument("--orig-label", default="radius14 (original)")
    ap.add_argument("--new-label", default="radius22 (expanded)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--times", type=float, nargs="+", required=True,
                    help="requested times in seconds (nearest analysed frame)")
    ap.add_argument("--control-times", type=float, nargs="*", default=[],
                    help="extra control times; snapped to nearest 'ok' "
                         "quality_flag frame within --snap-ok-s")
    ap.add_argument("--snap-ok-s", type=float, default=3.0)
    ap.add_argument("--video-root", default=None)
    args = ap.parse_args()

    video = args.video
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- static inputs -------------------------------------------------
    setups = {v["video"]: v for v in
              json.loads(SETUP_JSON.read_text(encoding="utf-8"))["videos"]}
    prompts = json.loads(PROMPT_JSON.read_text(encoding="utf-8"))["videos"]
    prompt = prompts[video] if isinstance(prompts, dict) else \
        [v for v in prompts if v.get("video") == video][0]
    crop_par = tuple(int(x) for x in prompt["crop_xywh"])

    # Use the SAME axis guides the tracker used (applied slope per video).
    guides = load_axis_guides(TRACKER_GUIDES_JSON)
    applied_slope = float(guides.get(video, {}).get("applied_slope", 0.0) or 0.0)
    cfg_axis, geom = axs.corrected_axis_geometry(setups[video], applied_slope)

    manifest = pd.read_csv(MANIFEST_CSV)
    vrows = manifest[manifest["video"] == video]
    rel = str(vrows.iloc[0].video_relpath)

    video_root = Path(args.video_root) if args.video_root else None
    if video_root is None:
        for r in DEFAULT_VIDEO_ROOTS:
            if Path(r).exists():
                video_root = Path(r)
                break
        else:
            video_root = Path(DEFAULT_VIDEO_ROOTS[0])
    vid_path = video_root / rel

    # ---- npz + consensus ----------------------------------------------
    slug = slugify(video)
    zo = np.load(Path(args.orig_dir) / "qtime_matrices" / f"{slug}_qtime_mats.npz")
    zn = np.load(Path(args.new_dir) / "qtime_matrices" / f"{slug}_qtime_mats.npz")

    def find_cons(dirpath):
        for name in ("wall_echo_axis_fullvideo_consensus.csv",
                     "wall_echo_axis_fullvideo_consensus.csv.gz"):
            p = Path(dirpath) / name
            if p.exists():
                return p
        raise FileNotFoundError(f"no consensus csv under {dirpath}")

    cons_o = consensus_lookup(find_cons(args.orig_dir), video)
    cons_n = consensus_lookup(find_cons(args.new_dir), video)

    # ---- whole-video summary stats ------------------------------------
    so, sn = frame_stats(cons_o.reset_index(drop=True)), \
        frame_stats(cons_n.reset_index(drop=True))
    so.update(matrix_stability_stats(zo))
    sn.update(matrix_stability_stats(zn))
    summary = {
        "video": video,
        "orig_dir": str(args.orig_dir), "new_dir": str(args.new_dir),
        "orig_label": args.orig_label, "new_label": args.new_label,
        "orig": so, "new": sn,
    }
    (out_dir / "radius_comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    rows = []
    for k in sorted(set(so) | set(sn)):
        if k == "quality_flag_counts":
            continue
        rows.append({"metric": k, args.orig_label: so.get(k),
                     args.new_label: sn.get(k)})
    for qf in sorted(set(so.get("quality_flag_counts", {})) |
                     set(sn.get("quality_flag_counts", {}))):
        rows.append({"metric": f"quality_flag={qf}",
                     args.orig_label: so.get("quality_flag_counts", {}).get(qf, 0),
                     args.new_label: sn.get("quality_flag_counts", {}).get(qf, 0)})
    pd.DataFrame(rows).to_csv(out_dir / "radius_comparison_summary.csv",
                              index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- frame selection ----------------------------------------------
    # Pick frame_idx values present in BOTH npz (analysed sets should match).
    common = np.intersect1d(zo["frame_idx"], zn["frame_idx"])
    zo_sec = dict(zip(zo["frame_idx"].tolist(), zo["seconds"].tolist()))
    zn_sec = dict(zip(zn["frame_idx"].tolist(), zn["seconds"].tolist()))
    ok_flags = set(cons_o.index[cons_o["quality_flag"] == "ok"].tolist())

    def pick(t, snap_ok):
        # candidate common frames sorted by |sec - t|
        secs = np.array([zo_sec[f] for f in common])
        order = np.argsort(np.abs(secs - t))
        if snap_ok:
            for i in order[:200]:
                f = int(common[i])
                if f in ok_flags and abs(zo_sec[f] - t) <= args.snap_ok_s:
                    return f
        return int(common[order[0]])

    picks = []  # (label_kind, requested_t, frame_idx)
    for t in args.times:
        picks.append(("requested", float(t), pick(float(t), False)))
    for t in args.control_times:
        picks.append(("control", float(t), pick(float(t), True)))

    # de-dup on frame_idx keeping first occurrence
    seen, uniq = set(), []
    for kind, t, fi in picks:
        if fi not in seen:
            seen.add(fi)
            uniq.append((kind, t, fi))
    picks = uniq

    # ---- decode video once --------------------------------------------
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"cv2 could not open {vid_path}")
    cache = {}

    def get_crop(fi):
        fi = int(fi)
        if fi in cache:
            return cache[fi]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        crop = None
        if ok:
            cx, cy, cw, ch = crop_par
            crop = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)[cy:cy + ch, cx:cx + cw]
        cache[fi] = crop
        return crop

    zo_f2i = {int(f): i for i, f in enumerate(zo["frame_idx"])}
    zn_f2i = {int(f): i for i, f in enumerate(zn["frame_idx"])}

    sel_rows = []
    for kind, t, fi in picks:
        crop = get_crop(fi)
        sec_o = float(zo["seconds"][zo_f2i[fi]])
        sec_n = float(zn["seconds"][zn_f2i[fi]])
        row_o = cons_o.loc[fi] if fi in cons_o.index else None
        row_n = cons_n.loc[fi] if fi in cons_n.index else None

        def stat(row, col):
            if row is None or col not in row or pd.isna(row[col]):
                return "NA"
            return f"{float(row[col]):.2f}"

        def nfb(row):
            if row is None or "n_fallback_q" not in row or pd.isna(row["n_fallback_q"]):
                return "NA"
            return str(int(row["n_fallback_q"]))

        title_bits = [
            f"{kind} t={t:.1f}s -> frame {fi} (orig {sec_o:.2f}s / new {sec_n:.2f}s)",
            f"W orig={stat(row_o, 'surface_weighted_width_px')}px "
            f"new={stat(row_n, 'surface_weighted_width_px')}px",
            f"ev orig={stat(row_o, 'evidence_fraction')} "
            f"new={stat(row_n, 'evidence_fraction')}",
            f"fb orig={nfb(row_o)} new={nfb(row_n)}",
            f"qflag orig={row_o['quality_flag'] if row_o is not None else 'NA'} "
            f"new={row_n['quality_flag'] if row_n is not None else 'NA'}",
        ]
        if crop is None:
            print(f"WARN: could not decode frame {fi}; skipping panel")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.6), dpi=150)
        for ax, z, f2i, lab in ((axes[0], zo, zo_f2i, args.orig_label),
                               (axes[1], zn, zn_f2i, args.new_label)):
            draw_overlay(ax, crop, z, geom, cfg_axis, f2i[fi])
            ax.set_title(lab, fontsize=9)
        fig.suptitle(f"{video}\n" + "\n".join(title_bits), fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        out_png = out_dir / f"compare_{slug}__{kind}_t{t:.1f}_f{fi}.png"
        fig.savefig(out_png)
        plt.close(fig)
        sel_rows.append({"kind": kind, "requested_t": t, "frame_idx": fi,
                         "seconds_orig": sec_o, "seconds_new": sec_n,
                         "png": str(out_png)})
        print(f"wrote {out_png}")

    cap.release()
    pd.DataFrame(sel_rows).to_csv(out_dir / "comparison_frame_selection.csv",
                                  index=False)
    (out_dir / "comparison_metadata.json").write_text(json.dumps({
        "video": video, "video_relpath": rel,
        "orig_dir": str(args.orig_dir), "new_dir": str(args.new_dir),
        "orig_label": args.orig_label, "new_label": args.new_label,
        "applied_slope": applied_slope,
        "crop_xywh": list(crop_par),
        "requested_times_s": args.times,
        "control_times_s": args.control_times,
        "overlay_semantics": "yellow=near wall, magenta=far wall, x=fallback; "
                             "raw tracked output, not manual annotations",
    }, indent=2), encoding="utf-8")
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
