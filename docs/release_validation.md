# Release validation notes

Validation performed on 2026-12-10 before the v0.1.0 release candidate. The v0.1.1 documentation-only patch was additionally rebuilt successfully (`uv build`) after these edits.

## Environment

- Python 3.11 (Linux/WSL development environment)
- numpy 2.4.6, pandas 3.1.2, scipy 1.17.1, opencv 5.1.0, matplotlib 3.11.2, Pillow 13.0.0
- Package invoked through `PYTHONPATH=src python -m ultrasound_vasculai`

## Automated checks

- `uvai --help`: passed; all expected subcommands present.
- `uvai validate --project examples/day1_cutoff`: passed; all core dependencies importable and example configs present.
- `python -m compileall -q src tests`: passed.
- `pytest -q`: **4 passed** (CLI parser/config merge/override tests and optional-manual-validation dtype test).
- `uvai run --project /tmp/uvai_smoke --dry-run --set tracking.search_radius_px=18 --no-review-pack`: passed; confirmed CLI overrides propagate to the full-video stage command.

## End-to-end smoke test

Command sequence:

```bash
uvai create-example --output /tmp/uvai_smoke
uvai run --project /tmp/uvai_smoke \
  --max-analysed-frames 450 \
  --no-pump-inference
uvai run --project /tmp/uvai_smoke --stages pump_inference
```

Result: exit code 0 for the complete truncated-video pipeline and the separate
spectral-inference stage.

Observed stage outputs included:

- sparse surface tracks: 1008 q-rows, 63 consensus frames, no missing requested frames
- reliable axis guide: quality approximately 0.888
- full-video consensus: 450 rows, no missing decoded frames
- motion-QC CSV and figure
- pulse rows/cycles, pulse figures, and metadata
- cycle-QC table/figures
- dilation time-series figure and overview
- optimization audit tables/figures/report
- weird-frame review HTML/contact sheet with 11 panels
- spectral inference correctly confirmed the pre-reviewed constant 7 rpm example protocol (inferred rpm 7.0, high confidence)

Two matplotlib warnings appeared in the intentionally truncated smoke test
(empty legend in one motion-QC diagnostic and singular x-limits in a pulse
figure). They did not affect pipeline completion or output generation and are
expected to be less relevant for full-length videos; they should be cleaned up
in a future patch release.

## Known release limitations

- End-to-end validation was performed on the bundled truncated example, not on
  a fresh multi-video user dataset.
- Development/testing centred on Linux/WSL. The code is portable Python, but
  native Windows/macOS usage should be treated as beta.
- Dynamic-centre recovery scripts are included as advanced tools but are not a
  batch-validated default workflow.

## Wheel and onboarding checks

- `uv build`: passed; both source distribution and wheel were generated.
- A fresh virtual environment installed the wheel successfully.
- Installed `uvai validate`: passed.
- Installed `uvai create-example`: passed; bundled video and pre-finalized config
  were present in the copied example project.
- Simulated onboarding using the bundled example video:
  - `uvai init --video-dir ... --project ...`: passed; inventory, setup HTML, and frames generated.
  - copied the reference exported `wall_echo_setup.json` into the generated setup directory.
  - `uvai finalize --project ...`: passed; generated crop coordinates exactly matched the bundled pre-finalized example (`x1=48.9, y1=49.7, x2=45.3, y2=81.8`, setup frame 3626).
- Final rebuilt wheel installed into `/tmp/uvai_final_env`; `pytest` against the repository tests passed there (**4 passed**) and the `--no-pulse-rate-detection` alias was present in the installed CLI help.
