# ultrasound-vasculAI

Semi-automated ultrasound vessel wall-tracking and pulsatile dilation analysis.

ultrasound-vasculAI is a command-line tool (`uvai`) for measuring pulsatile
changes in vessel width from ultrasound video. You place one across-vessel
transect per video in a browser once, and the pipeline tracks the near and far
vessel walls through the whole recording, fits a pulse-by-pulse model of width
change, and produces QC tables, dilation time-series plots, an optimization
audit, and an image review pack for frames that need a human look.

This is **research software** (MIT license, v0.1.1). The tracker is
semi-automated and user-initialized — it is not automatic vessel detection —
and the checks below should be read before using the outputs.

## Features

- **Browser-based setup**: one transect click per video; the tool builds crop
  regions, tracking configs, a manifest, and a pump-protocol template for you.
- **Full-video wall tracking**: per-position ("q") near/far wall tracks with
  confidence weighting, robust spatial-temporal consensus, and explicit
  fallback/interpolation handling.
- **Motion and width QC**: frame-motion estimation, width spike detection,
  evidence fractions, and per-row QC masks.
- **Pump/rpm inference**: optional spectral inference of pump revolutions per
  minute from the tracked width signal (4 pulses/revolution, so pulse
  frequency = rpm/15 Hz).
- **Pulse fitting and cycle QC**: fitted systolic baseline and pulse waveform,
  per-cycle systolic/diastolic widths, and per-cycle "use tier" QC
  (good / review / low_confidence).
- **Dilation time-series plots**: per-video and overview plots of width and
  percent change.
- **Optimization audit + weird-frame review pack**: transparent triage metrics
  and exact per-q overlay images for frames worth eyeballing.
- **Optional depth calibration**: pixel-to-millimetre conversion via
  ultrasound depth-tick detection or a manually set scale, adding a mm axis
  to plots.

## Before analysing: what to check

- **The tracker is semi-automated and user-initialized** — it is not automatic
  vessel detection. It follows walls you initialize; a bad transect or a wall
  that leaves the search region can produce wrong tracks. That is what the QC
  columns, use tiers, and review pack are for — inspect them for whichever
  endpoints your analysis uses (systolic/maximum width, diastolic/minimum
  width, amplitude, baseline).
- **Absolute millimetre measurements are supported** when the
  pixel-to-millimetre calibration is correct. The `calibrate` stage can
  auto-detect depth ticks on GE-style ultrasound displays, but tick layouts
  differ between scanners and machines — if auto-detection fails or looks
  wrong, measure the scale yourself and set `scale_calibration.px_per_mm`
  (and `user_confirmed=true` after checking) in
  `config/pump_protocol_batch.json`. Within-video percent/relative change does
  not require calibration and remains a useful endpoint on its own.
- **Abrupt sustained changes may be real.** Drug, probe, or protocol changes
  can produce genuine step changes in vessel width. The audit flags sustained
  steps for *visual review*; they are not automatically treated as artefacts.
- **Dynamic-centre recovery is advanced and manual.** A two-pass
  coarse-to-fine mode exists for videos where walls make very large rapid
  excursions, but it is off by default, requires expert review of the result,
  and is not batch-safe. See `docs/configuration.md`.

## Quickstart

Requirements: Python 3.10+ and the dependencies in `pyproject.toml`
(numpy, pandas, scipy, matplotlib, opencv-python, Pillow). A conda
environment is also provided in `environment.yml`.

```bash
git clone https://github.com/camKD98/ultrasound-vasculAI.git
cd ultrasound-vasculAI

# Option A: conda/mamba
conda env create -f environment.yml
conda activate ultrasound-vasculai
pip install .

# Option B: pip-only (into any Python >= 3.10 environment)
pip install .
```

Then check the install:

```bash
uvai validate
uvai validate --project path/to/your/project   # also checks project configs
```

## Try the bundled example

A small real example video with pre-finalized configs ships under
`examples/day1_cutoff`. Copy it into a runnable project and run the pipeline:

```bash
uvai create-example --output demo
uvai run --project demo
```

See `examples/day1_cutoff/README.md` for details and expected outputs. Full
runtime depends on your machine; the example video is about two minutes long.

## Analysing a new dataset

The workflow has four steps: scan, click, finalize, run.

### 1. Scan videos and build the setup package

```bash
uvai init --video-dir /path/to/videos --project my_project
```

`init` looks for `*_converted.mp4` files in `--video-dir`, writes
`project/config/pipeline_config.json`, `project/project.json`, and a
`project/setup/` folder containing a local web page and sample frames.

### 2. Place transects in the browser

```bash
uvai serve-setup --project my_project --port 8777
```

Open `http://localhost:8777/` in a browser. For each video, navigate to a frame
where the vessel is clearly visible and click the two endpoints of one
across-vessel transect (near wall to far wall). Export the result as
`wall_echo_setup.json` into `my_project/setup/` (the page offers a copy/export
button).

### 3. Finalize configs

```bash
uvai finalize --project my_project
```

This converts your clicks into tracking coordinates and writes the config
files the pipeline needs into `my_project/config/`:
`wall_echo_setup_batch.json`, `prompt_config_batch.json`,
`experiment_manifest_batch.csv`, `pump_protocol_batch.json`, and
`batch_validation.csv`.

**Before running**, open `config/batch_validation.csv` and fix any rows with
missing endpoints or invalid crops, and review `config/pump_protocol_batch.json`
(protocol segments/rpm and `user_confirmed` flags). See
`docs/configuration.md`.

### 4. Run the pipeline

```bash
uvai run --project my_project
```

This executes every stage in order (calibration is off by default): sparse
surface tracking, axis-guide estimation, full-video tracking, motion QC,
spectral pump inference, pulse fitting, cycle QC, dilation plots,
optimization audit, and the weird-frame review pack. Outputs land in
`my_project/results/`. Runtime scales with total video length; a smoke test is
possible with `--max-analysed-frames 500` or by restricting videos with
`--videos`. See `docs/pipeline.md` for stage details and restart options, and
`docs/qc_interpretation.md` before trusting the numbers.

## Key outputs

All under `<project>/results/`:

| Path | Contents |
|---|---|
| `axis_fullvideo/wall_echo_axis_fullvideo_consensus.csv(.gz)` | Per analysed frame: widths, evidence, quality flags |
| `axis_fullvideo/qtime_matrices/*.npz` | Exact per-q wall positions (review overlays use these) |
| `motion_qc/wall_echo_axis_fullvideo_motion_qc.csv.gz` | Width/motion QC columns per row |
| `pump_inference/` | Spectral rpm inference windows and inferred protocol JSON |
| `pulse_analysis/wall_echo_axis_fullvideo_pulse_rows.csv.gz` | Per-row pulse fits + QC masks |
| `pulse_analysis/wall_echo_axis_fullvideo_pulse_cycles.csv` | Per-cycle systolic/diastolic widths |
| `pulse_analysis/cycle_qc/` | Cycle-level QC tiers and summary |
| `dilation_timeseries/` | Per-video and overview dilation plots |
| `optimization_audit/` | Triage metrics, review cases, figures |
| `weird_frame_review/` | Static HTML + per-video contact sheets of flagged frames |

## Feature toggles and settings

Common `uvai run` options:

- `--stages surface,fullvideo` — run a subset of stages (see `docs/pipeline.md`
  for valid names and ordering).
- `--videos name1,name2` — restrict full-video tracking and downstream stages
  to matching videos.
- `--max-analysed-frames N` — cap analysed frames (debug/smoke test).
- `--dry-run` — print the commands without executing them.
- `--set section.key=value` — override any `pipeline_config.json` value
  (repeatable). E.g. `--set tracking.search_radius_px=18` or
  `--set review_pack.max_panels=5`.
- `--no-motion-qc`, `--no-pump-inference` (alias `--no-pulse-rate-detection`), `--no-pulse-analysis`,
  `--no-cycle-qc`, `--no-plots`, `--no-audit`, `--no-review-pack` — disable
  whole stages.
- `--skip-frame-motion` — keep width QC but skip video motion estimation.

See `docs/configuration.md` for every parameter.

## Example outputs

Two figures from `docs/figures/` illustrate typical pipeline output:

![Example dilation time series](docs/figures/acetylcholine_dilation_selected.png)

*A per-video dilation time series: measured width, fitted pulse waveform,
percent change relative to the reference width, and per-cycle QC tiers
shown as marker styles.*

![Wall-tracking overlay at a flagged frame](docs/figures/acetylcholine_wall_identity_t444.png)

*A review-pack overlay at a frame flagged for visual inspection. Yellow =
near-wall tracks, magenta = far-wall tracks, `o` = direct detection,
`x` = fallback/interpolated position. Checking overlays like this is how you
confirm the tracked walls sit on the vessel echoes.*

## Troubleshooting

- **`uvai validate` reports a missing module** — install dependencies
  (`pip install .` or the conda env), then re-run.
- **`uvai run` says "missing finalized config files"** — run `uvai finalize`
  first; it produces the four required files in `config/`.
- **A video is skipped or flagged in `batch_validation.csv`** — fix the
  transect clicks (re-export `wall_echo_setup.json` and re-run `finalize`), or
  edit the config rows directly.
- **Pulse fits look flat / all NaN** — check `pump_protocol_batch.json` (rpm
  segments may be wrong or `user_confirmed=false`), and check the motion QC
  table for long `detected==False` stretches.
- **Weird widths at isolated times** — inspect the matching panels in
  `results/weird_frame_review/`; spikes that revert immediately are usually
  tracking artefacts, while sustained steps may be real (see caveats).
- **Windows/macOS/Linux** — the CLI is plain Python and should run on all
  three, but development and testing have centred on Linux/WSL; please report
  platform-specific issues.

## Documentation

- `docs/pipeline.md` — stage-by-stage pipeline, inputs/outputs, restarting.
- `docs/configuration.md` — every `pipeline_config.json` parameter and the
  pump protocol JSON.
- `docs/qc_interpretation.md` — how to read QC columns, tiers, the audit, and
  the review pack before using results scientifically.
- `examples/day1_cutoff/README.md` — the bundled example.

## Citation

If you use this software, please cite it (see `CITATION.cff`). A DOI has not
yet been assigned; please check the repository for the latest citation
information.

## License

MIT License — see `LICENSE`. Copyright (c) 2026 Cambrin Kemble-Diaz.
