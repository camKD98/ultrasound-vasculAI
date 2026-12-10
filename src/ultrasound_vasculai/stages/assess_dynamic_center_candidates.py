#!/usr/bin/env python3
"""Assess dynamic-centre candidates against original fixed-centre tracking.

This is a triage aid, not an automatic acceptance rule. The central question
is whether dynamic centres mainly repair originally low-evidence frames while
preserving frames that were already high-evidence in the original tracking.
Final selection should still be expert/visual and per-video.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(path, low_memory=False)


def safe_mean(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return float(x.mean()) if len(x) else np.nan


def assess_video(orig, dyn):
    ix = orig.index.intersection(dyn.index)
    if len(ix) == 0:
        raise ValueError("no frame overlap")
    o = orig.loc[ix].copy()
    d = dyn.loc[ix].copy()
    ow = pd.to_numeric(o["surface_weighted_width_px"], errors="coerce")
    dw = pd.to_numeric(d["surface_weighted_width_px"], errors="coerce")
    wd = (dw - ow).abs()
    oe = pd.to_numeric(o["evidence_fraction"], errors="coerce")
    de = pd.to_numeric(d["evidence_fraction"], errors="coerce")
    ev_delta = de - oe

    out = {
        "n_common_frames": int(len(ix)),
        "detected_delta": float(d["detected"].astype(bool).mean() -
                                o["detected"].astype(bool).mean()),
        "evidence_delta_mean": float(ev_delta.mean()),
        "fallback_q_delta_mean": float(pd.to_numeric(d["n_fallback_q"], errors="coerce").mean() -
                                       pd.to_numeric(o["n_fallback_q"], errors="coerce").mean()),
        "widthdiff_median_abs_px": float(wd.median()),
        "widthdiff_frac_gt5": float((wd > 5).mean()),
        "widthdiff_frac_gt10": float((wd > 10).mean()),
    }

    subsets = {
        "orig_high_evidence": oe >= 0.75,
        "orig_low_evidence": oe < 0.50,
        "orig_quality_ok": o["quality_flag"].astype(str) == "ok",
    }
    for name, mask in subsets.items():
        mask = np.asarray(mask.fillna(False) if hasattr(mask, "fillna") else mask)
        n = int(mask.sum())
        out[f"{name}_n"] = n
        if n:
            out[f"{name}_widthdiff_median_abs_px"] = float(wd[mask].median())
            out[f"{name}_widthdiff_frac_gt5"] = float((wd[mask] > 5).mean())
            out[f"{name}_evidence_delta_mean"] = float(ev_delta[mask].mean())
        else:
            out[f"{name}_widthdiff_median_abs_px"] = np.nan
            out[f"{name}_widthdiff_frac_gt5"] = np.nan
            out[f"{name}_evidence_delta_mean"] = np.nan

    high_ev_delta = out["orig_high_evidence_evidence_delta_mean"]
    low_ev_delta = out["orig_low_evidence_evidence_delta_mean"]
    # Transparent heuristic labels for prioritisation only. They are not
    # intended to accept/reject a method without overlay review.
    if (np.isfinite(high_ev_delta) and high_ev_delta >= -0.03
            and np.isfinite(low_ev_delta) and low_ev_delta >= 0.20):
        triage = "strong_candidate_review_visually"
    elif np.isfinite(high_ev_delta) and high_ev_delta <= -0.10:
        triage = "caution_overrides_high_evidence"
    elif np.isfinite(low_ev_delta) and low_ev_delta > 0:
        triage = "mixed_candidate_review_visually"
    else:
        triage = "no_clear_benefit"
    out["triage_suggestion"] = triage
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original-consensus", required=True)
    ap.add_argument("--dynamic-consensus", action="append", required=True,
                    help="dynamic consensus CSV; may be repeated")
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    orig = read(args.original_consensus)
    dyn_parts = [read(p) for p in args.dynamic_consensus]
    dyn = pd.concat(dyn_parts, ignore_index=True)
    dyn = dyn.drop_duplicates(["video", "frame_idx"], keep="last")

    rows = []
    for video in sorted(set(dyn["video"].astype(str))):
        o = orig[orig["video"].astype(str) == video].set_index("frame_idx")
        d = dyn[dyn["video"].astype(str) == video].set_index("frame_idx")
        if len(o) == 0:
            continue
        rec = {"video": video, **assess_video(o, d)}
        rows.append(rec)
    out = pd.DataFrame(rows)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    meta = {
        "script": str(Path(__file__).resolve()),
        "original_consensus": str(Path(args.original_consensus).resolve()),
        "dynamic_consensus": [str(Path(p).resolve()) for p in args.dynamic_consensus],
        "interpretation": {
            "strong_candidate_review_visually":
                "dynamic improves originally low-evidence frames and mostly "
                "preserves original high-evidence evidence",
            "caution_overrides_high_evidence":
                "dynamic materially reduces evidence in frames that were "
                "originally high-evidence; often a wrong-wall warning",
            "mixed_candidate_review_visually":
                "some low-evidence improvement but insufficiently selective; "
                "visual wall-identity review required",
        },
        "rows": rows,
    }
    meta_path = Path(args.output_json) if args.output_json else \
        out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    show = [c for c in ["video", "triage_suggestion", "evidence_delta_mean",
                        "orig_high_evidence_evidence_delta_mean",
                        "orig_low_evidence_evidence_delta_mean",
                        "orig_high_evidence_widthdiff_frac_gt5",
                        "orig_low_evidence_widthdiff_frac_gt5"]
            if c in out.columns]
    print(out[show].round(4).to_string(index=False))
    print(f"wrote {out_path}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
