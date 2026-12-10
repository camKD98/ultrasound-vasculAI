# Example: Day 1 cutoff

This folder contains a small **real** example project: one ~2-minute
ultrasound video (`videos/Day1_cutoff20240813185808_converted.mp4`,
~7,250 frames at ~60 fps) plus **pre-finalized** configuration files, so you
can run the whole pipeline without the interactive transect-placement step.

The video is a genuine recording redistributed with permission for software
demonstration — it is not synthetic data. The configs in `config/` were
prepared once for this video; the pump protocol is marked as a pre-reviewed
example (`user_confirmed=true` for demonstration) — verify protocols yourself
for any real dataset.

## Run it

The example is not a project until it has a `project.json`, so copy it first:

```bash
uvai create-example --output demo
uvai run --project demo
```

`create-example` copies this folder to `./demo` and writes a portable
`project.json` pointing at `demo/videos`. (`--force` overwrites a non-empty
output directory.)

To inspect without running:

```bash
uvai run --project demo --dry-run     # print every stage command
uvai validate --project demo          # check dependencies + configs
```

## What you should get

Under `demo/results/`:

- `axis_fullvideo/` — consensus width table, per-q tracks, qtime NPZ matrices
- `motion_qc/` — QC'd table + per-video QC figures
- `pump_inference/` — spectral rpm inference (should recover ~7 rpm for this
  recording)
- `pulse_analysis/` — pulse rows, cycles, and `cycle_qc/` tiers
- `dilation_timeseries/` — per-video plot + overview contact sheet
- `optimization_audit/` — triage summary and review cases
- `weird_frame_review/` — open `weird_frame_review_index.html` in a browser to
  see flagged frames with exact wall overlays

A good first check: open the dilation plot and the review index and confirm
the tracked walls sit on the vessel echoes.

## Runtime

Runtime depends on your machine — the video is ~2 minutes (~7k frames) and
the full-video tracking stage is the slow part. Expect tens of minutes on a
desktop CPU; use `--max-analysed-frames 500` for a quick smoke test, or
`--stages surface,guides` etc. to run parts. See `docs/pipeline.md` for stage
names and `docs/qc_interpretation.md` before interpreting results.
