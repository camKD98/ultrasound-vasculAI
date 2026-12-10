#!/usr/bin/env python3
"""Build temporally predictive per-wall search-centre priors from a first-pass run.

The first-pass tracker uses fixed nominal transect endpoints as candidate and
fallback centres. That is fragile when a wall undergoes large rapid excursions:
at the peak of the movement the true echo can leave the fixed search region,
while in low-evidence frames the fallback placeholders snap back toward the
nominal endpoint. This script derives a conservative time-varying centreline
from the first-pass q-time matrices. The centreline is deliberately smooth in
time and across q; it is only a prior centre, not the final wall track.

Model per wall:
    position[t, q] = q_shape[q] + common_excursion[t] + noise

q_shape is a weighted median over time for each q. common_excursion is a
weighted median across q for each frame, using only non-fallback wall
candidates with positive evidence. Missing excursions are interpolated, then
lightly median/Gaussian smoothed. Because the downstream tracker still searches
a local radius around these centres, the prior does not need pixel-perfect
high-frequency accuracy; it needs to keep the search region and fallback
placeholders near the moving wall.

Outputs one compressed NPZ per video:
  near_center_mat, far_center_mat  (n_analysed, n_q) float32
  frame_idx, seconds, q_values
  plus diagnostic shape/excursion/valid-count arrays.

Example:
  python modern_prototype/build_dynamic_center_priors.py \
    --video Day_2_4.46microm_epctcn_20240814112316 \
    --input-dir modern_prototype/results/batch_wall_echo/search_radius_experiment/radius22 \
    --output-dir modern_prototype/results/batch_wall_echo/search_radius_experiment/dynamic_centers_radius22
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

REPO = Path(__file__).resolve().parent.parent
MP = REPO / "modern_prototype"
sys.path.insert(0, str(MP))
from run_wall_echo_axis_fullvideo import slugify  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default="",
                   help="video name substring or exact stem; empty processes all NPZs in input-dir")
    p.add_argument("--input-dir", required=True,
                   help="first-pass tracker output containing qtime_matrices/")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--min-wall-score", type=float, default=0.1,
                   help="minimum non-fallback wall score used as a centre-prior observation")
    p.add_argument("--min-valid-q", type=int, default=3,
                   help="minimum valid q positions for estimating a frame excursion")
    p.add_argument("--median-filter-frames", type=int, default=5,
                   help="temporal median-filter width in analysed frames (made odd; 1 disables)")
    p.add_argument("--smooth-sigma-frames", type=float, default=1.0,
                   help="light Gaussian smoothing sigma in analysed frames (0 disables)")
    p.add_argument("--spatial-median-q", type=int, default=3,
                   help="across-q median-filter width for final centres (made odd; 1 disables)")
    return p.parse_args()


def weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    v, w = values[ok], weights[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[min(np.searchsorted(cdf, 0.5), len(v) - 1)])


def odd_at_least_one(n):
    n = max(int(n), 1)
    return n if n % 2 else n + 1


def filter_time(x, median_frames, sigma):
    y = np.asarray(x, dtype=float).copy()
    m = odd_at_least_one(median_frames)
    if m > 1:
        y = median_filter(y, size=m, mode="nearest")
    if sigma and float(sigma) > 0:
        y = gaussian_filter1d(y, sigma=float(sigma), mode="nearest")
    return y


def wall_centers(pos, fb, score, conf, args):
    """Return (centres, diagnostics) for one wall."""
    pos = np.asarray(pos, dtype=float)
    fb = np.asarray(fb).astype(bool)
    score = np.asarray(score, dtype=float)
    conf = np.asarray(conf, dtype=float)
    n_t, n_q = pos.shape
    valid = np.isfinite(pos) & (~fb) & np.isfinite(score) & \
        (score >= float(args.min_wall_score))
    # q_confidence already includes fallback/spatial/temporal downweights. It
    # is shared by both walls, so a bad opposite wall can conservatively
    # downweight good evidence here, but it cannot invent positive evidence.
    # The small floor prevents zero-confidence but otherwise plausible positive
    # evidence from being discarded outright.
    weights = np.clip(score, 0.0, None) * np.maximum(np.clip(conf, 0.0, None), 1e-4)
    weights[~valid] = 0.0

    shape = np.full(n_q, np.nan)
    for q in range(n_q):
        shape[q] = weighted_median(pos[:, q], weights[:, q])
        if not np.isfinite(shape[q]):
            vv = np.isfinite(pos[:, q]) & (~fb[:, q])
            if vv.any():
                shape[q] = float(np.nanmedian(pos[vv, q]))
            elif np.isfinite(pos[:, q]).any():
                shape[q] = float(np.nanmedian(pos[:, q]))
    finite_shape = np.isfinite(shape)
    if not finite_shape.any():
        raise ValueError("no finite wall positions available for centre prior")
    shape[~finite_shape] = float(np.nanmedian(shape[finite_shape]))

    excursion = np.full(n_t, np.nan)
    valid_count = np.zeros(n_t, dtype=np.int16)
    weight_sum = np.zeros(n_t, dtype=float)
    for t in range(n_t):
        dev = pos[t] - shape
        ww = weights[t]
        ok = np.isfinite(dev) & (ww > 0)
        valid_count[t] = int(ok.sum())
        weight_sum[t] = float(np.sum(ww[ok]))
        if ok.sum() >= int(args.min_valid_q):
            excursion[t] = weighted_median(dev[ok], ww[ok])

    x = np.arange(n_t)
    ok = np.isfinite(excursion)
    if ok.any():
        exc_interp = np.interp(x, x[ok], excursion[ok])
    else:
        exc_interp = np.zeros(n_t, dtype=float)
    exc_smooth = filter_time(exc_interp, args.median_filter_frames,
                             args.smooth_sigma_frames)
    centers = shape[None, :] + exc_smooth[:, None]
    sm_q = odd_at_least_one(args.spatial_median_q)
    if sm_q > 1 and n_q >= sm_q:
        centers = median_filter(centers, size=(1, sm_q), mode="nearest")
    centers = centers.astype(np.float32)
    diagnostics = {
        "shape": shape.astype(np.float32),
        "excursion_raw": excursion.astype(np.float32),
        "excursion_interpolated": exc_interp.astype(np.float32),
        "excursion_smoothed": exc_smooth.astype(np.float32),
        "valid_count": valid_count,
        "weight_sum": weight_sum.astype(np.float32),
        "valid_fraction": float(valid.mean()),
        "excursion_observed_fraction": float(np.isfinite(excursion).mean()),
        "max_interpolation_gap_frames": int(max_gap(ok)),
    }
    return centers, diagnostics


def max_gap(mask):
    """Longest run of False in a boolean vector."""
    longest = cur = 0
    for v in mask:
        if v:
            cur = 0
        else:
            cur += 1
            longest = max(longest, cur)
    return longest


def process_npz(path, outdir, args):
    z = np.load(path)
    video = path.name[:-len("_qtime_mats.npz")] if path.name.endswith("_qtime_mats.npz") else path.stem
    try:
        near, nd = wall_centers(z["near_mid_mat"], z["near_fallback_mat"],
                                z["near_score_mat"], z["conf_mat"], args)
        far, fd = wall_centers(z["far_mid_mat"], z["far_fallback_mat"],
                               z["far_score_mat"], z["conf_mat"], args)
        frame_idx = z["frame_idx"].copy()
        seconds = z["seconds"].copy()
        q_values = z["q_values"].copy()
    finally:
        z.close()
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{video}_dynamic_centers.npz"
    arrays = {
        "near_center_mat": near,
        "far_center_mat": far,
        "frame_idx": frame_idx,
        "seconds": seconds,
        "q_values": q_values,
    }
    for prefix, d in (("near", nd), ("far", fd)):
        for key in ("shape", "excursion_raw", "excursion_interpolated",
                    "excursion_smoothed", "valid_count", "weight_sum"):
            arrays[f"{prefix}_{key}"] = d[key]
    np.savez_compressed(out, **arrays)
    summary = {
        "video": video,
        "input_npz": str(path),
        "output_npz": str(out),
        "parameters": {
            "min_wall_score": args.min_wall_score,
            "min_valid_q": args.min_valid_q,
            "median_filter_frames": odd_at_least_one(args.median_filter_frames),
            "smooth_sigma_frames": args.smooth_sigma_frames,
            "spatial_median_q": odd_at_least_one(args.spatial_median_q),
        },
        "near": {k: nd[k] for k in ("valid_fraction", "excursion_observed_fraction",
                                     "max_interpolation_gap_frames")},
        "far": {k: fd[k] for k in ("valid_fraction", "excursion_observed_fraction",
                                    "max_interpolation_gap_frames")},
        "method": ("non-fallback positive-score observations; q-specific weighted-median shape "
                   "plus per-frame weighted-median common excursion; interpolation and light "
                   "temporal/spatial smoothing; centres are priors, not final wall positions"),
    }
    json_path = outdir / f"{video}_dynamic_centers_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(f"  valid frac near/far: {nd['valid_fraction']:.3f}/{fd['valid_fraction']:.3f}; "
          f"observed excursion frac near/far: "
          f"{nd['excursion_observed_fraction']:.3f}/{fd['excursion_observed_fraction']:.3f}")
    return summary


def main():
    args = parse_args()
    indir = Path(args.input_dir) / "qtime_matrices"
    if not indir.exists():
        raise FileNotFoundError(f"no qtime_matrices directory under {args.input_dir}")
    paths = sorted(indir.glob("*_qtime_mats.npz"))
    if args.video:
        needle = args.video.lower()
        paths = [p for p in paths if needle in p.name.lower()]
    if not paths:
        raise FileNotFoundError(f"no matching qtime NPZs in {indir}")
    summaries = []
    for p in paths:
        try:
            summaries.append(process_npz(p, Path(args.output_dir), args))
        except Exception as exc:
            print(f"WARNING: failed to build dynamic-centre prior from {p}: {exc}")
            summaries.append({"input_npz": str(p), "error": str(exc)})
    index_path = Path(args.output_dir) / "dynamic_centers_index.json"
    index_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"wrote {index_path}")


if __name__ == "__main__":
    main()
