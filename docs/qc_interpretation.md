# Interpreting QC output

The pipeline deliberately separates *measurement* from *judgement*: it produces
widths plus transparent QC columns, tiers, an audit, and image overlays — and
leaves the final call to a human looking at the video. This page explains what
each layer means and what to inspect before using results scientifically.

## The main width column

`surface_weighted_width_px` in the consensus table is the primary width: a
confidence-weighted combination across all q (transect) positions, so a
minority of wrong q positions usually does not dominate. Other width columns
(`surface_median_width_px`, `surface_best_segment_width_px`,
`temporal_width_px`, per-wall midpoints) are diagnostics.

All widths are in **pixels**. Absolute millimetre values are supported when
`scale_calibration.px_per_mm` is correctly calibrated (see
`docs/configuration.md` — auto-detection targets GE-style depth ticks, so
verify or set the scale manually for other scanners). Within-video
percent/relative change does not require calibration.

## Consensus table (`axis_fullvideo` consensus CSV)

One row per analysed frame per video. Key columns:

| Column | Meaning |
|---|---|
| `surface_weighted_width_px` | Main measured width (px) |
| `evidence_fraction` | Fraction of q positions with usable echo evidence |
| `n_q_positions`, `n_q_nonfallback` | Transects analysed / with direct (non-fallback) positions |
| `n_near_fallback`, `n_far_fallback` | Fallback counts per wall |
| `mean_q_confidence`, `total_q_confidence` | Aggregate per-q confidence |
| `spatial_mad_px` | Spread of widths across q positions (high = walls disagree along the vessel) |
| `detected` | Frame passed the evidence gate |
| `quality_flag` | `ok`, `low_confidence`, `missing_frame`, etc. — diagnostic, not a hard exclusion |

Exact per-q wall positions live in `qtime_matrices/*.npz` and are what the
review-pack overlays draw.

## Motion QC table (`motion_qc` CSV)

Adds diagnostic columns; measured columns are untouched.

- `qc_width_baseline_px`, `qc_width_resid_px`, `qc_width_jump_px_s` — rolling
  baseline, residual, and frame-to-frame rate of change of the width.
- `qc_width_spike` — 0/1 for **isolated brief** excursions that revert to
  baseline on both sides. Sustained changes are deliberately *not* flagged:
  they may be real (drug/probe/protocol).
- `qc_motion_dx_px/dy_px/mag_px/mag_per_s/z/flag` — probe-motion estimate from
  phase correlation. Motion is a **covariate/diagnostic only** — ultrasound
  tissue motion is non-rigid and pulsatile, so treat it as a hint, not truth.
- `qc_motion_supported_width_spike` — width spikes coinciding with strong
  local motion. These are hard-excluded from pulse fitting.

## QC masks in the pulse rows table

Three related but different masks — do not confuse them:

| Mask | Used for | Excludes |
|---|---|---|
| `qc_valid_primary` | Strict diagnostic only | `detected==False`, `quality_flag!=ok`, motion-supported spikes, rows in the user-set `analysis_end_s` tail. **Phase/width biased** (wide/systolic rows often have low evidence) — not used for fitting. |
| `qc_valid_wall_strict` | Final/non-flagged width endpoints | Everything in primary **plus** rows where either wall's direct fraction < `min_wall_direct_fraction` (default 0.625). |
| `qc_valid_pulse_input` | Pulse fitting | Non-finite width, motion-supported spikes, analysis-tail rows, and rows with no echo evidence. Deliberately *includes* low-evidence/high-spatial-MAD rows; robust fitting handles them. |

Exclusion reasons are stored alongside (`qc_exclusion_reason`,
`qc_pulse_exclusion_reason`, `qc_wall_strict_exclusion_reason`). If pulse fits
look wrong, check which reason dominates — e.g. long `no_echo_evidence` runs
usually mean tracking failure, not physiology.

## Pulse rows and cycles

`pulse_rows.csv.gz` adds per-row `pulse_fit_width_px`,
`pulse_baseline_width_px`, phase, and the masks above.
`pulse_cycles.csv` has one row per cycle with `width_systolic_px`,
`width_diastolic_px`, amplitudes, and `partial_cycle`/`bad_cycle` flags.

**Endpoint guidance**: cycle rows provide systolic/maximum and
diastolic/minimum widths plus pulse amplitude — which endpoints to use is a
scientific decision for your experiment. Whichever endpoints you rely on, base
your summaries on the per-cycle QC tiers below and visually check flagged
cycles in the review pack.

## Cycle-level QC tiers

`cycle_qc/wall_echo_axis_fullvideo_pulse_cycles_qc.csv` adds, per cycle:

- Nearest-row diagnostics at each fitted extremum (raw width, evidence
  fraction, QC reasons, time offset) — catches cycles whose extremum is
  supported by the model rather than direct wall evidence.
- Local support windows around systole/diastole (counts, evidence fractions,
  width percentiles over pulse-input rows).
- Artifact-contamination counts (hard-excluded rows, motion-supported spikes,
  zero-evidence rows within the cycle).
- Pulse SNR (`pulse_amplitude_px / resid_mad_px`).
- Boolean flags: `low_snr`, `systole_sparse_direct_evidence`,
  `diastole_sparse_direct_evidence`, `artifact_contaminated`,
  `edge_or_partial`, `bad_cycle`.
- **Use tiers** — `qc_systolic_width_use_tier`,
  `qc_diastolic_width_use_tier`, `qc_pulse_amplitude_use_tier`, each
  `good` / `review` / `low_confidence`. `low_confidence` means the value is
  NaN, the cycle is bad, or multiple conditions fail; `review` means exactly
  one condition fails. In the dilation plots, filled markers = good, open =
  review, x/grey = low_confidence.

Practical rule: build scientific summaries on `good` cycles; treat `review`
cycles as usable-with-caution after a visual check; exclude or separately
report `low_confidence` cycles.

## Optimization audit

`optimization_audit/` ranks videos by transparent metrics: evidence and
fallback fractions, QC tier fractions (e.g. `frac_cycles_sys_tier_good`),
pulse SNR/amplitude coverage, sustained-step detection, and an
`audit_priority_tier` (high/medium/low) with per-check explanations in
`optimization_audit_video_summary.csv` and `optimization_audit_review_cases.csv`.

The audit is **triage, not truth**: a high-priority video is one worth looking
at first, and a sustained width step is a *review trigger*, not an artefact
verdict — drug, probe, or protocol changes can be physiological.

## Weird-frame review pack

`weird_frame_review/weird_frame_review_index.html` is the primary human-QC
tool. Open it in a browser; it shows contact sheets and individual panels for
the most interesting frames per video (jumps, spikes, low evidence, width
extremes, audit cases). `weird_frame_selection.csv` records why each frame was
chosen.

Overlay legend:

- faint white lines — q transects (the analysis lines across the vessel)
- yellow markers — near-wall tracked positions (one per q)
- magenta markers — far-wall tracked positions (one per q)
- `o` — direct (non-fallback) detection for that q
- `x` — fallback/interpolated position for that q (explicit fallback, *not*
  automatically "wrong" — a wrong branch can still be a round marker)

Panels show the raw algorithm output, not annotations.

## What to visually inspect before scientific use

Minimum sensible checklist per video:

1. **Transect placement** — the vessel should be centred in the crop with both
   walls visible at the clicked frame.
2. **Review-pack contact sheet** — do yellow/magenta markers sit on the actual
   wall echoes through the video, including at flagged frames? Watch for one
   wall jumping to a deeper/shallower parallel line (a classic failure,
   especially on the far wall at some q positions).
3. **Dilation plot** — do fitted systolic/diastolic markers and tier styling
   look consistent with the video? Are there unexplained steps or flat
   segments?
4. **Audit summary** — is the video's priority tier justified by what you see?
5. **Protocol JSON** — are rpm segments, analysis windows, and
   `user_confirmed` flags correct for this recording?

If a specific video/period fails, options are: fix the transect and re-run,
restrict the analysis window (`analysis_start_s`/`analysis_end_s`), mark the
problem region for exclusion, or — for large-excursion failures only — try the
expert dynamic-centre workflow in `docs/configuration.md` and compare
carefully.
