# Configuration reference

Two kinds of configuration matter:

1. **`config/pipeline_config.json`** — algorithm parameters, written by
   `uvai init` with defaults. Override per-run with
   `uvai run --project p --set section.key=value` (repeatable; not persisted),
   or edit the file for permanent changes.
2. **`config/pump_protocol_batch.json`** — per-video pump protocol (rpm
   segments, analysis window, mm scale calibration). Written by `finalize`,
   optionally updated by spectral inference and depth calibration. **This file
   encodes scientific assumptions — review it before analysing.**

`--set` syntax: `--set section.key=value`. Values are parsed as JSON where
possible (`true`, `false`, `null`, numbers, quoted strings); otherwise treated
as a string. Only two levels deep (`section.key`) are supported.

```bash
uvai run --project my_project \
  --set tracking.search_radius_px=18 \
  --set review_pack.max_panels=5 \
  --set motion_qc.skip_motion=true
```

## `surface` — sparse first-pass tracking

Used by `run_wall_echo_surface.py` on a sparse subset of frames to seed the
axis guides. Most weights are shared with `tracking` below.

| Key | Default | Meaning |
|---|---|---|
| `time_stride` | 3 | Analyse every Nth frame in the sparse pass |
| `roi_half_width_px` / `roi_step_px` | 15 / 2 | Half-width and spacing of the local search strip around each transect point |
| `pad_frames` | 30 | Context frames padded around analysed frames |
| `max_candidates` | 4 | Echo candidates considered per position per frame |
| `move_weight`, `width_weight`, `sep_weight` | 0.08 / 0.02 / 0.02 | Temporal-consistency cost weights (position move, width change, wall separation change) |
| `spatial_position_weight`, `spatial_width_weight`, `spatial_sep_weight` | 0.4 / 0.25 / 0.05 | Spatial-consistency weights across neighbouring q positions |
| `coupling_weight` | 0.1 | Near/far wall coupling weight |
| `iterations` | 2 | Optimisation passes per frame |
| `anchor_weight` | 0.2 | Pull toward the previous/anchor position |
| `bracket_bonus` | 0.0 | Bonus for candidates bracketed by neighbours |
| `brightness_weight` | 0.8 | Weight on echo brightness in candidate scoring |
| `fallback_cost` | 1.5 | Penalty applied to fallback/interpolated candidates |
| `min_evidence_fraction` | 0.5 | Minimum fraction of q positions with evidence for a frame to count as `detected` |
| `min_mean_min_score` | 0.0 | Minimum mean candidate score gate |
| `max_spatial_mad_px` | 3.0 | Median-absolute-deviation gate across q positions |

Guidance: leave defaults unless a specific video misbehaves. Increasing
`search`-related radii (`roi_half_width_px`, `tracking.search_radius_px`)
helps walls that move far between frames but also admits more wrong-echo
candidates — prefer the dynamic-centre mode (below) over globally enlarging
the radius.

## `axis_guides`

Used by `estimate_batch_axis_guides.py`.

| Key | Default | Meaning |
|---|---|---|
| `guide_min_points` | 5 | Minimum sparse points needed to fit a guide |
| `guide_quality_min` | 0.10 | Minimum guide-fit quality to be used |
| `guide_slope_tolerance` | 0.15 | Allowed slope deviation for guide segments |

## `tracking` — full-video tracking

Same weight/candidate keys as `surface`, plus:

| Key | Default | Meaning |
|---|---|---|
| `search_radius_px` | 14.0 | Local search radius around the axis-guide centre for each wall position (~1.3 mm at the typical ~10.5 px/mm scale). Increase cautiously — larger radii can latch onto deeper/wrong wall lines. |
| `chunk_analysed_frames` / `chunk_overlap_analysed_frames` | 1000 / 150 | Long videos are processed in overlapping chunks for memory |
| `low_confidence_threshold` | 0.02 | `mean_q_confidence` below this adds `quality_flag=low_confidence` (diagnostic only; does not change `detected`) |
| `dynamic_centers_dir` | "" | Directory of `<video>_dynamic_centers.npz` priors for two-pass dynamic-centre tracking. Empty = fixed centres (default, recommended). |
| `dynamic_centers_error_policy` | "fallback" | What to do when a video's prior NPZ is missing/corrupt: `fallback` keeps fixed centres for that video |

### Dynamic-centre mode (advanced — read before use)

When a vessel wall undergoes a very large, rapid excursion (e.g. near-collapse
under drug or pump protocol changes), the true wall echo can leave the fixed
`search_radius_px` region, and fallback positions snap back toward the nominal
transect endpoint — producing tracks that look plausible but are wrong.

The dynamic-centre workflow:

1. Produce a first-pass full-video run (optionally with a larger
   `search_radius_px`).
2. Build per-wall centre priors:

   ```bash
   python src/ultrasound_vasculai/stages/build_dynamic_center_priors.py \
     --video <video_name> --input-dir <dir containing qtime_matrices> \
     --output-dir <prior_dir>
   ```

   (The stage scripts are also packaged inside the installed
   `ultrasound_vasculai.stages` module; there is no dedicated `uvai` subcommand
   for this yet.)
3. Re-run tracking with the priors:

   ```bash
   uvai run --project p --stages fullvideo,motion_qc,pulse,cycle_qc,plots,audit,review \
     --set tracking.dynamic_centers_dir=<prior_dir> \
     --set tracking.search_radius_px=10
   ```

   With priors active, `search_radius_px` becomes a *local* radius around the
   moving centre rather than the fixed nominal endpoint.

**Caveats**: this is expert-level and was validated on individual problem
videos only — it is **not** established as batch-safe. Dynamic centres can
recover true large excursions but can also stabilise onto wrong branches.
Always inspect the weird-frame review pack and compare QC/audit outputs
against the fixed-centre run before using results scientifically. Videos
without a prior file are unaffected.

## `depth_calibration`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | false | Run the `calibrate` stage (GE-style depth-tick detection → `px_per_mm`, to be verified) |
| `frame_idx` | 0 | Video frame used for tick detection (0 = first frame) |

Auto-detected scales need verification: tick layouts differ between scanners
and displays, so confirm the detected tick grid in `results/depth_calibration/`
figures/report before trusting mm values, and set `user_confirmed=true` in the
protocol JSON after visual review. If detection does not match your scanner,
measure the pixel-per-mm scale yourself and set `scale_calibration.px_per_mm`
manually instead.

## `motion_qc`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Master switch for motion QC and all downstream analysis stages |
| `skip_motion` | false | Width QC only; skip per-video motion estimation (`--skip-frame-motion`) |
| `baseline_half_window_s` | 0.4 | Half-window (s) for the rolling-median width baseline |
| `spike_sigma_mult` | 3.0 | Robust-sigma multiplier for isolated width-spike threshold |
| `spike_min_resid_px` | 2.5 | Minimum absolute residual (px) for a spike |
| `spike_max_duration_s` | 0.6 | Maximum duration of an isolated spike; longer excursions are treated as sustained changes, not spikes |
| `motion_z_threshold` | 5.0 | Per-video robust z-score threshold for motion outliers |
| `motion_mag_per_s_min` | 1.5 | Minimum motion magnitude rate (px/s) considered |
| `motion_support_z` | 8.0 | Local motion z above which a width spike is "motion-supported" |
| `motion_support_window_s` | 0.25 | Neighbourhood around a spike checked for supporting motion |

## `pump_inference`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Spectral rpm inference; produces `pump_protocol_batch_spectral.json` preferred by downstream stages. Disable (`--no-pump-inference` (alias `--no-pulse-rate-detection`)) to use only the reviewed protocol. |

## `pulse_analysis`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Pulse fitting + all downstream stages |
| `min_wall_direct_fraction` | 0.625 | Minimum per-wall direct (non-fallback) fraction for `qc_valid_wall_strict` endpoint rows. 0.625 = at least 5/8 of q positions direct on each wall. |

## `cycle_qc`, `plots`, `audit`, `review_pack`

| Section | Keys | Meaning |
|---|---|---|
| `cycle_qc` | `enabled` | Per-cycle QC tiers and flags |
| `plots` | `enabled` | Dilation time-series figures |
| `audit` | `enabled` | Optimization audit metrics/cases |
| `review_pack` | `enabled`, `max_panels` (11), `dedup_s` (1.0), `pair_offset_s` (4.0) | Weird-frame review pack: max panels per video, minimum seconds between selected frames, offset pairing frames |

## `pump_protocol_batch.json` — review required

This file defines, per video: `segments` (piecewise-constant `rpm(t)` with
`t_start_s`/`t_end_s`/`rpm`/`label`), `analysis_start_s`/`analysis_end_s`
(rows outside are excluded from fitting), and `scale_calibration`
(`px_per_mm`, `status`, `user_confirmed`, tick-detection diagnostics).

- The pump has **4 pulses per revolution**, so pulse frequency = rpm/15 Hz and
  phase is the time integral of that frequency. Wrong rpm segments directly
  corrupt phase and cycle boundaries.
- Entries inferred from filenames or spectra are marked
  `user_confirmed=false` / `review_status` provisional — **inspect the video
  and confirm or edit rpm, segment times, and analysis windows before
  scientific use.** To confirm, copy the file, edit, set
  `review_status: "user_confirmed"`, `user_confirmed: true`, and add
  `user_correction_notes`; pass the edited file via the protocol JSON
  mechanism used by the stage scripts.
- `scale_calibration.px_per_mm` enables absolute-mm reporting and axes;
  relative/percent analysis does not require it. Automatic calibration uses
  GE-style depth-tick detection, which may not match every scanner or display
  layout — for other systems, set `px_per_mm` manually (e.g. from known
  depth-tick spacing or a calibration phantom) and set `user_confirmed=true`
  after checking.

## Known limitations / inconsistencies to be aware of

- `analyze_fullvideo_pulse.py` contains a hard-coded fallback analysis-end
  time (270 s) for one specific epicatechin video when the protocol JSON does
  not specify `analysis_end_s`. This is dataset-specific legacy behaviour; for
  new datasets always set `analysis_end_s` explicitly where trailing footage
  is unusable.
- `--videos` is a substring filter for `fullvideo`/`motion_qc`/`pulse` but
  requires full video names for the `review` stage. Explicitly listing
  `calibrate` in `--stages` runs calibration even when `depth_calibration.enabled`
  is false; otherwise calibration is opt-in through the config.
- Stage scripts carry their own argparse defaults pointing at the original
  development paths; the CLI always passes explicit paths, so these defaults
  only matter if you invoke stage scripts directly.
