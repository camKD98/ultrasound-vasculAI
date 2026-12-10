# Pipeline stages

This document describes what `uvai run` does, stage by stage: inputs, outputs,
and how to restart or subset the pipeline. All paths below are relative to a
project directory created by `uvai init` (or `uvai create-example`).

## Project layout

```
my_project/
  project.json                  # video_dir, source_root, provenance
  config/
    pipeline_config.json        # tunable parameters (see configuration.md)
    batch_video_inventory.csv   # scanned videos (fps, size, duration, hints)
    wall_echo_setup_batch.json  # your clicked transects (crop coords)
    prompt_config_batch.json    # per-video condition/crop/ROI settings
    experiment_manifest_batch.csv
    pump_protocol_batch.json    # rpm segments + scale calibration (review!)
    batch_validation.csv        # setup sanity checks per video
  setup/                        # interactive transect page + sample frames
  results/
    surface/                    # sparse tracking pass
    axis_guides/                # estimated vessel axis guides
    axis_fullvideo/             # full-video tracking + consensus + qtime NPZs
    motion_qc/                  # motion/width QC table + figures
    pump_inference/             # spectral rpm inference (if enabled)
    pulse_analysis/             # pulse rows, cycles, cycle_qc/
    dilation_timeseries/        # plots
    optimization_audit/         # triage metrics/cases/figures
    weird_frame_review/         # overlay review pack
    pipeline_state.json         # record of the last run
```

## Setup stages (before `uvai run`)

### `uvai init`

Scans `--video-dir` for `*_converted.mp4`, records per-video metadata
(fps, resolution, frame count, duration, filename hints) into
`config/batch_video_inventory.csv`, and writes the `setup/` folder: an
`index.html` review page, extracted sample frames (original + enhanced), and a
default setup JSON.

### `uvai serve-setup` + browser clicks

Serves `setup/` on localhost. For each video you pick a frame where the vessel
is clear and click the two ends of one across-vessel transect. Exporting writes
`setup/wall_echo_setup.json`.

### `uvai finalize`

Reads `setup/wall_echo_setup.json` + the inventory and writes into `config/`:

- `wall_echo_setup_batch.json` — per-video transect endpoints in crop
  coordinates, plus separation/search-radius limits.
- `prompt_config_batch.json` — per-video condition, crop rectangle, and legacy
  ROI used for motion estimation.
- `experiment_manifest_batch.csv` — the analysed-frame manifest.
- `pump_protocol_batch.json` — provisional pump protocol template (rpm segments
  inferred from filenames/spectra, `user_confirmed=false` where guessed).
- `batch_validation.csv` — per-video status; check for missing endpoints,
  ambiguous protocols, or invalid crops **before** running.

## `uvai run` stages

Stage order is fixed; each stage consumes the outputs of earlier ones.

```
calibrate -> surface -> guides -> fullvideo -> motion_qc
         -> pump_inference -> pulse -> cycle_qc -> plots -> audit -> review
```

`calibrate` only runs when `depth_calibration.enabled` is true (default off —
mm axes are optional and require calibration). Feature toggles can remove downstream
stages automatically (e.g. `--no-motion-qc` stops everything after
`fullvideo`).

### calibrate — depth-scale calibration (optional, off by default)

Script: `calibrate_ultrasound_depth_scale.py`.
Reads the manifest and source videos, detects depth ticks on a chosen frame,
and writes `results/depth_calibration/` (CSV/JSON +
`protocol_update_report.json`) and updates `pump_protocol_batch.json` with
`scale_calibration.px_per_mm`. Tick detection is tuned for GE-style depth
scales; layouts differ between ultrasound scanners and displays, so always
inspect the detection figures and report before trusting mm values — or set
`px_per_mm` manually in the protocol JSON (see
`docs/configuration.md`). Enable with `--set depth_calibration.enabled=true`.

### surface — sparse surface tracking

Script: `run_wall_echo_surface.py`.
Inputs: setup JSON, manifest, prompt config, source videos.
Runs a sparse subset of frames/positions to get initial near/far wall
positions. Outputs under `results/surface/`:

- `wall_echo_surface_qtime_tracks.csv.gz` — per-q track rows (feeds guides).
- `wall_echo_surface_comparison.csv`, `wall_echo_surface_summary.csv`.
- `wall_echo_surface_run_metadata.json`.

### guides — axis-guide estimation

Script: `estimate_batch_axis_guides.py`.
Fits smooth axis guides (the vessel centreline direction along the video) from
the sparse tracks. Outputs `results/axis_guides/wall_echo_axis_guides.json`
and `wall_echo_axis_guide_frames.csv.gz`. Guides constrain the full-video pass
to plausible wall geometry.

### fullvideo — full-video axis-guided tracking

Script: `run_wall_echo_axis_fullvideo.py`.
The core tracking stage: every analysed frame, every q transect, both walls,
searching a local radius around the axis guides. Outputs under
`results/axis_fullvideo/`:

- `wall_echo_axis_fullvideo_consensus.csv(.gz)` — one row per analysed frame
  with consensus widths (`surface_weighted_width_px` is the main width),
  evidence fractions, fallback counts, `detected`, `quality_flag`, and QC
  columns. See `docs/qc_interpretation.md`.
- `qtime_tracks/<video>_qtime_tracks.csv.gz` — per-q rows.
- `qtime_matrices/<video>_qtime_mats.npz` — compressed matrices of every q
  position's near/far midpoints, widths, confidence, and fallback flags. The
  weird-frame review pack renders overlays from these exact matrices.
- `wall_echo_axis_fullvideo_run_metadata.json`.

`--videos` (substring match) and `--max-analysed-frames` apply here.

### motion_qc — motion and width QC

Script: `postprocess_fullvideo_motion_qc.py`.
Adds diagnostic columns to a copy of the consensus table — measured widths are
never modified. Outputs under `results/motion_qc/`:

- `wall_echo_axis_fullvideo_motion_qc.csv.gz` — the table consumed by pulse
  fitting: width baseline/residual/jump columns, `qc_width_spike`,
  `qc_motion_*` phase-correlation columns, `qc_motion_flag`,
  `qc_motion_supported_width_spike`.
- `motion_qc_metadata.json`, `fig_motion_qc_<video>.png` per video.
- `--skip-frame-motion` computes width QC but skips video decoding/motion.

### pump_inference — spectral pump-frequency inference (optional)

Script: `infer_batch_pump_frequency.py`.
Spectrally analyses the tracked width signal to infer pump rpm(t) per video
(4 pulses/rev → pulse Hz = rpm/15). Writes `results/pump_inference/`:
`batch_pump_frequency_windows.csv`, `batch_pump_frequency_inference.csv`, and
`pump_protocol_batch_spectral.json` — which downstream stages then prefer over
the reviewed `pump_protocol_batch.json`. Disable with `--no-pump-inference` to
use the reviewed/filename protocol instead.

### pulse — pulse fitting

Script: `analyze_fullvideo_pulse.py`.
Fits the pulsatile width waveform per video: phase is the time integral of
pulse frequency from the protocol, and a robust (Huber) local fit produces
`pulse_fit_width_px` and `pulse_baseline_width_px` per row plus QC masks
(`qc_valid_primary`, `qc_valid_wall_strict`, `qc_valid_pulse_input` — see
`docs/qc_interpretation.md`). Outputs under `results/pulse_analysis/`:

- `wall_echo_axis_fullvideo_pulse_rows.csv.gz` — original columns + pulse fit.
- `wall_echo_axis_fullvideo_pulse_cycles.csv` — one row per pulse cycle:
  `width_systolic_px`/`t_systolic_s`, `width_diastolic_px`, amplitude, phase.
- `pulse_diagnostics` CSV, `pulse_metadata.json`, `fig_pulse_full_<video>.png`.

### cycle_qc — cycle-level QC

Script: `postprocess_pulse_cycle_qc.py`.
For each cycle: nearest-row diagnostics at the fitted extrema, local
pulse-input evidence in a window around each extremum, artifact-contamination
counts, pulse SNR, and boolean flags (`low_snr`,
`systole_sparse_direct_evidence`, `diastole_sparse_direct_evidence`,
`artifact_contaminated`, `edge_or_partial`, `bad_cycle`). Assigns per-cycle
use tiers `qc_systolic_width_use_tier`, `qc_diastolic_width_use_tier`,
`qc_pulse_amplitude_use_tier` ∈ {good, review, low_confidence}. Outputs under
`results/pulse_analysis/cycle_qc/`: the QC'd cycle table, per-video summary
CSV/JSON, figures, metadata.

### plots — dilation time-series plots

Script: `plot_batch_dilation_timeseries.py`.
Per-video two-panel figures (raw/fitted width + percent change vs pulse
baseline, with QC-tier marker styles and rpm step on a secondary axis) plus
`fig_dilation_timeseries_<video>.png`, the
`batch_dilation_timeseries_overview.png` contact sheet, and
`batch_dilation_timeseries_index.csv`. If the protocol has a positive
`px_per_mm`, a mm axis is added alongside the pixel/percent axes.

### audit — optimization audit

Script: `audit_batch_optimization.py`.
Transparent triage metrics per video (evidence fractions, fallback rates, QC
tier fractions, pulse SNR, sustained-step detection, audit priority score and
tier), per-video diagnostic figures, the overview heatmap, and a review-cases
table. Outputs under `results/optimization_audit/`:
`optimization_audit_video_summary.csv`, `optimization_audit_review_cases.csv`,
figures, `optimization_audit_metadata.json`. This is a triage tool — it ranks
what to look at; it does not decide truth.

### review — weird-frame review pack

Script: `review_batch_weird_frames.py`.
Selects a small set of interesting frames per video (regime jumps, motion
spikes, low-evidence/fallback frames, width extremes, audit cases) and renders
the exact stored per-q tracks on the video frames. Outputs under
`results/weird_frame_review/`:

- `weird_frame_review_index.html` — open this in a browser to page through.
- `fig_weird_frames_<video>.png` — per-video contact sheets.
- `panels/<video>__<nn>_<case>.png` — individual panels.
- `weird_frame_selection.csv` — why each panel was selected.

Overlay semantics: faint white lines = q transects; yellow = near wall;
magenta = far wall; `o` = direct detection; `x` = fallback/interpolated.
These are the raw algorithm outputs, not manual annotations.

## Restarting and subsetting

- **Run a subset**: `uvai run --project p --stages pulse,cycle_qc,plots,audit,review`
  reuses existing upstream outputs. Stages must appear in pipeline order and
  their inputs must already exist.
- **Re-run one video**: `--videos` filters `fullvideo`, `motion_qc`, and `pulse`
  by substring; for `review` it requires full video names. Earlier stages
  (surface/guides) always process all videos.
- **Smoke test**: `--max-analysed-frames 500` caps analysed frames in
  `fullvideo` (downstream stages then see a truncated consensus).
- **Config overrides**: `--set section.key=value` applies on top of
  `pipeline_config.json` for that run only (not persisted). Repeatable.
- **Dry run**: `--dry-run` prints every stage command without executing.
- **Stage gates**: disabling `motion_qc` removes all downstream analysis
  stages; disabling `pulse_analysis` removes pulse/cycle_qc/plots/audit.
  `calibrate` is skipped by default because mm calibration is optional. It runs
  when `depth_calibration.enabled=true` or when explicitly requested with
  `--stages calibrate,...`.

## Advanced: dynamic-centre recovery (manual, not default)

For videos where a wall makes a very large rapid excursion and leaves the
fixed search radius, a two-pass approach exists:

1. Run the pipeline normally (or a broader-radius pass) to get qtime matrices.
2. `python -m ultrasound_vasculai.stages.build_dynamic_center_priors` is not a
   console script; invoke the stage file directly, e.g.
   `python src/ultrasound_vasculai/stages/build_dynamic_center_priors.py
   --video <name> --input-dir <dir-with-qtime_matrices>
   --output-dir <dir-for-npz>`.
3. Re-run tracking with `--set tracking.dynamic_centers_dir=<dir>` (or set
   `dynamic_centers_dir` in `pipeline_config.json`). `tracking.search_radius_px`
   then acts as a *local* radius around the moving prior centres.
   `dynamic_centers_error_policy` (`fallback` default) controls behaviour when
   a prior file is missing/corrupt.

This mode is **expert-level**: it has only been exercised on individual
problem videos, not across a batch, and it can trade stability for excursion
recovery. Always
compare overlays and QC before using its outputs scientifically. Videos
without a prior NPZ keep fixed centres, so unaffected videos are unchanged.
