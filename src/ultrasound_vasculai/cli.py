"""Command-line orchestration for ultrasound-vasculAI.

The heavy numerical stages intentionally remain as audited script files under
``ultrasound_vasculai/stages``. This module provides a project-centred,
reproducible command sequence around them.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
STAGES_DIR = PACKAGE_DIR / "stages"
REPO_ROOT = PACKAGE_DIR.parent.parent

DEFAULT_CONFIG: dict[str, Any] = {
    "surface": {
        "time_stride": 3,
        "roi_half_width_px": 15.0,
        "roi_step_px": 2.0,
        "pad_frames": 30,
        "max_candidates": 4,
        "move_weight": 0.08,
        "width_weight": 0.02,
        "sep_weight": 0.02,
        "spatial_position_weight": 0.4,
        "spatial_width_weight": 0.25,
        "spatial_sep_weight": 0.05,
        "coupling_weight": 0.1,
        "iterations": 2,
        "anchor_weight": 0.2,
        "bracket_bonus": 0.0,
        "brightness_weight": 0.8,
        "fallback_cost": 1.5,
        "min_evidence_fraction": 0.5,
        "min_mean_min_score": 0.0,
        "max_spatial_mad_px": 3.0,
    },
    "axis_guides": {
        "guide_min_points": 5,
        "guide_quality_min": 0.10,
        "guide_slope_tolerance": 0.15,
    },
    "tracking": {
        "time_stride": 3,
        "roi_half_width_px": 15.0,
        "roi_step_px": 2.0,
        "search_radius_px": 14.0,
        "chunk_analysed_frames": 1000,
        "chunk_overlap_analysed_frames": 150,
        "max_candidates": 4,
        "move_weight": 0.08,
        "width_weight": 0.02,
        "sep_weight": 0.02,
        "spatial_position_weight": 0.4,
        "spatial_width_weight": 0.25,
        "spatial_sep_weight": 0.05,
        "coupling_weight": 0.1,
        "iterations": 2,
        "anchor_weight": 0.2,
        "bracket_bonus": 0.0,
        "brightness_weight": 0.8,
        "fallback_cost": 1.5,
        "min_evidence_fraction": 0.5,
        "min_mean_min_score": 0.0,
        "max_spatial_mad_px": 3.0,
        "low_confidence_threshold": 0.02,
        "dynamic_centers_dir": "",
        "dynamic_centers_error_policy": "fallback",
    },
    "depth_calibration": {
        "enabled": False,
        "frame_idx": 0,
    },
    "motion_qc": {
        "enabled": True,
        "baseline_half_window_s": 0.4,
        "spike_sigma_mult": 3.0,
        "spike_min_resid_px": 2.5,
        "spike_max_duration_s": 0.6,
        "motion_z_threshold": 5.0,
        "motion_mag_per_s_min": 1.5,
        "motion_support_z": 8.0,
        "motion_support_window_s": 0.25,
        "skip_motion": False,
    },
    "pump_inference": {
        "enabled": True,
    },
    "pulse_analysis": {
        "enabled": True,
        "min_wall_direct_fraction": 0.625,
    },
    "cycle_qc": {
        "enabled": True,
    },
    "plots": {
        "enabled": True,
    },
    "audit": {
        "enabled": True,
    },
    "review_pack": {
        "enabled": True,
        "max_panels": 11,
        "dedup_s": 1.0,
        "pair_offset_s": 4.0,
    },
}

STAGE_ORDER = [
    "calibrate", "surface", "guides", "fullvideo", "motion_qc",
    "pump_inference", "pulse", "cycle_qc", "plots", "audit", "review",
]


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(base))
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def parse_value(text: str) -> Any:
    low = text.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"none", "null"}:
        return None
    try:
        return json.loads(text)
    except Exception:
        return text


def apply_overrides(config: dict[str, Any], assignments: list[str]) -> dict[str, Any]:
    for item in assignments:
        if "=" not in item:
            raise SystemExit(f"--set must be section.key=value, got: {item}")
        key, raw = item.split("=", 1)
        parts = key.split(".")
        if len(parts) != 2:
            raise SystemExit(f"--set must be section.key=value, got: {item}")
        section, name = parts
        config.setdefault(section, {})[name] = parse_value(raw)
    return config


def load_project(project: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = read_json(project / "project.json", {}) or {}
    cfg = read_json(project / "config" / "pipeline_config.json", {}) or {}
    return meta, deep_merge(DEFAULT_CONFIG, cfg)


def config_path(project: Path, name: str) -> Path:
    return project / "config" / name


def results_path(project: Path, name: str) -> Path:
    return project / "results" / name


def script_path(name: str) -> Path:
    p = STAGES_DIR / name
    if not p.exists():
        raise SystemExit(f"packaged stage script missing: {p}")
    return p


def add_config_options(cmd: list[str], options: dict[str, Any], skip: set[str] | None = None) -> list[str]:
    skip = skip or set()
    for key, value in options.items():
        if key in skip or key == "enabled" or value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            cmd.extend([flag, ",".join(str(x) for x in value)])
        elif value != "":
            cmd.extend([flag, str(value)])
    return cmd


def run_script(label: str, script: str, args: list[Any], dry_run: bool = False) -> None:
    cmd = [sys.executable, str(script_path(script))] + [str(a) for a in args]
    print(f"\n==> {label}\n    {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"<== {label} completed in {time.time() - t0:.1f}s", flush=True)


def write_default_project_files(project: Path, video_dir: Path, source_root: Path) -> None:
    (project / "config").mkdir(parents=True, exist_ok=True)
    (project / "setup").mkdir(parents=True, exist_ok=True)
    (project / "results").mkdir(parents=True, exist_ok=True)
    write_json(project / "config" / "pipeline_config.json", DEFAULT_CONFIG)
    write_json(project / "project.json", {
        "schema_version": 1,
        "created_by": "ultrasound-vasculAI",
        "video_dir": str(video_dir),
        "source_root": str(source_root),
        "notes": "source_root is the root used to resolve manifest video_relpath entries.",
    })


def cmd_init(args: argparse.Namespace) -> int:
    project = args.project.resolve()
    video_dir = args.video_dir.resolve()
    if not video_dir.exists():
        raise SystemExit(f"video directory does not exist: {video_dir}")
    source_root = args.source_root.resolve() if args.source_root else video_dir
    write_default_project_files(project, video_dir, source_root)
    run_script("prepare setup package", "prepare_batch_wall_echo_setup.py", [
        "--source-dir", video_dir,
        "--batch-dir", project / "config",
        "--output-dir", project / "setup",
        "--template", STAGES_DIR / "wall_echo_setup_template.html",
        "--frames-per-video", args.frames_per_video,
        "--fractions", args.fractions,
    ] + (["--max-videos", args.max_videos] if args.max_videos else []))
    print(f"\nProject initialised: {project}")
    print(f"Next: uvai serve-setup --project {project} --port 8777")
    print("Then click transect endpoints in the browser and export wall_echo_setup.json into the setup directory.")
    return 0


def cmd_serve_setup(args: argparse.Namespace) -> int:
    setup_dir = (args.project / "setup").resolve()
    if not (setup_dir / "index.html").exists():
        raise SystemExit(f"setup index.html not found in {setup_dir}; run uvai init first")
    print(f"Serving {setup_dir} at http://localhost:{args.port}/")
    print("Press Ctrl+C when finished. Export the JSON as wall_echo_setup.json in this directory.")
    subprocess.run([sys.executable, "-m", "http.server", str(args.port)], cwd=setup_dir, check=True)
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    project = args.project.resolve()
    setup_json = args.setup_json.resolve() if args.setup_json else project / "setup" / "wall_echo_setup.json"
    if not setup_json.exists():
        raise SystemExit(f"exported setup JSON not found: {setup_json}")
    run_script("finalize setup", "finalize_batch_wall_echo_setup.py", [
        "--setup-json", setup_json,
        "--inventory", project / "config" / "batch_video_inventory.csv",
        "--out-dir", project / "config",
        "--crop-margin-x", args.crop_margin_x,
        "--crop-margin-y", args.crop_margin_y,
        "--legacy-margin", args.legacy_margin,
        "--fractions", args.fractions,
    ])
    print(f"\nReview before tracking: {project / 'config' / 'batch_validation.csv'}")
    print(f"Review/edit pump protocols: {project / 'config' / 'pump_protocol_batch.json'}")
    return 0


def selected_stages(args: argparse.Namespace, cfg: dict[str, Any]) -> list[str]:
    if args.stages:
        stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    else:
        stages = list(STAGE_ORDER)
    unknown = sorted(set(stages) - set(STAGE_ORDER))
    if unknown:
        raise SystemExit(f"unknown stages: {unknown}; choices: {', '.join(STAGE_ORDER)}")
    # Feature gates remove downstream stages that cannot or should not run.
    if not cfg["motion_qc"].get("enabled", True):
        for x in ["motion_qc", "pump_inference", "pulse", "cycle_qc", "plots", "audit", "review"]:
            stages = [s for s in stages if s != x]
    if not cfg["pump_inference"].get("enabled", True):
        stages = [s for s in stages if s != "pump_inference"]
    if not cfg["pulse_analysis"].get("enabled", True):
        for x in ["pulse", "cycle_qc", "plots", "audit"]:
            stages = [s for s in stages if s != x]
    if not cfg["cycle_qc"].get("enabled", True):
        for x in ["cycle_qc", "plots", "audit"]:
            stages = [s for s in stages if s != x]
    if not cfg["plots"].get("enabled", True):
        stages = [s for s in stages if s != "plots"]
    if not cfg["audit"].get("enabled", True):
        stages = [s for s in stages if s != "audit"]
    if not cfg["review_pack"].get("enabled", True):
        stages = [s for s in stages if s != "review"]
    if not cfg["depth_calibration"].get("enabled", False) and not args.stages:
        stages = [s for s in stages if s != "calibrate"]
    return stages


def cmd_run(args: argparse.Namespace) -> int:
    project = args.project.resolve()
    meta, cfg = load_project(project)
    cfg = apply_overrides(cfg, args.set or [])
    if args.no_motion_qc:
        cfg["motion_qc"]["enabled"] = False
    if args.skip_frame_motion:
        cfg["motion_qc"]["skip_motion"] = True
    if args.no_pump_inference:
        cfg["pump_inference"]["enabled"] = False
    if args.no_pulse_analysis:
        cfg["pulse_analysis"]["enabled"] = False
    if args.no_cycle_qc:
        cfg["cycle_qc"]["enabled"] = False
    if args.no_plots:
        cfg["plots"]["enabled"] = False
    if args.no_audit:
        cfg["audit"]["enabled"] = False
    if args.no_review_pack:
        cfg["review_pack"]["enabled"] = False

    config = project / "config"
    results = project / "results"
    source_root = Path(args.source_root).resolve() if args.source_root else Path(meta.get("source_root") or meta.get("video_dir") or ".")
    setup = config / "wall_echo_setup_batch.json"
    manifest = config / "experiment_manifest_batch.csv"
    prompt = config / "prompt_config_batch.json"
    protocol = config / "pump_protocol_batch.json"
    required = [setup, manifest, prompt, protocol]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("missing finalized config files; run uvai finalize first:\n" + "\n".join(missing))

    stages = selected_stages(args, cfg)
    print(f"Running stages: {', '.join(stages) if stages else '(none)'}")

    if "calibrate" in stages:
        opts = dict(cfg["depth_calibration"])
        cmd = [
            "--manifest", manifest,
            "--source-root", source_root,
            "--output-dir", results / "depth_calibration",
            "--update-protocol-json", protocol,
        ]
        add_config_options(cmd, opts, skip={"enabled"})
        run_script("depth-scale calibration", "calibrate_ultrasound_depth_scale.py", cmd, args.dry_run)

    if "surface" in stages:
        cmd = [
            "--setup", setup,
            "--manifest", manifest,
            "--prompt-config", prompt,
            "--source-root", source_root,
            "--output-dir", results / "surface",
        ]
        add_config_options(cmd, cfg["surface"])
        run_script("sparse surface tracking", "run_wall_echo_surface.py", cmd, args.dry_run)

    if "guides" in stages:
        cmd = [
            "--guide-tracks", results / "surface" / "wall_echo_surface_qtime_tracks.csv.gz",
            "--output-dir", results / "axis_guides",
        ]
        add_config_options(cmd, cfg["axis_guides"])
        run_script("axis-guide estimation", "estimate_batch_axis_guides.py", cmd, args.dry_run)

    if "fullvideo" in stages:
        cmd = [
            "--setup", setup,
            "--manifest", manifest,
            "--prompt-config", prompt,
            "--source-root", source_root,
            "--axis-guides", results / "axis_guides" / "wall_echo_axis_guides.json",
            "--output-dir", results / "axis_fullvideo",
        ]
        add_config_options(cmd, cfg["tracking"])
        if args.videos:
            cmd.extend(["--videos", args.videos])
        if args.max_analysed_frames:
            cmd.extend(["--max-analysed-frames", str(args.max_analysed_frames)])
        run_script("full-video wall tracking", "run_wall_echo_axis_fullvideo.py", cmd, args.dry_run)

    motion_csv = results / "motion_qc" / "wall_echo_axis_fullvideo_motion_qc.csv.gz"
    if "motion_qc" in stages:
        consensus = results / "axis_fullvideo" / "wall_echo_axis_fullvideo_consensus.csv"
        if not consensus.exists() and (results / "axis_fullvideo" / "wall_echo_axis_fullvideo_consensus.csv.gz").exists():
            consensus = results / "axis_fullvideo" / "wall_echo_axis_fullvideo_consensus.csv.gz"
        cmd = [
            "--consensus", consensus,
            "--manifest", manifest,
            "--prompt-config", prompt,
            "--source-root", source_root,
            "--output-dir", results / "motion_qc",
        ]
        add_config_options(cmd, cfg["motion_qc"], skip={"enabled"})
        if args.videos:
            cmd.extend(["--videos", args.videos])
        run_script("motion and width QC", "postprocess_fullvideo_motion_qc.py", cmd, args.dry_run)

    inferred_protocol = results / "pump_inference" / "pump_protocol_batch_spectral.json"
    if "pump_inference" in stages:
        cmd = [
            "--input-csv", motion_csv,
            "--protocol-json", protocol,
            "--output-dir", results / "pump_inference",
        ]
        run_script("spectral pump-frequency inference", "infer_batch_pump_frequency.py", cmd, args.dry_run)

    analysis_protocol = inferred_protocol if cfg["pump_inference"].get("enabled", True) and inferred_protocol.exists() else protocol
    if args.dry_run and cfg["pump_inference"].get("enabled", True):
        analysis_protocol = inferred_protocol

    rows = results / "pulse_analysis" / "wall_echo_axis_fullvideo_pulse_rows.csv.gz"
    cycles = results / "pulse_analysis" / "wall_echo_axis_fullvideo_pulse_cycles.csv"
    cycles_qc = results / "pulse_analysis" / "cycle_qc" / "wall_echo_axis_fullvideo_pulse_cycles_qc.csv"

    if "pulse" in stages:
        cmd = [
            "--qc-csv", motion_csv,
            "--protocol-json", analysis_protocol,
            "--output-dir", results / "pulse_analysis",
        ]
        add_config_options(cmd, cfg["pulse_analysis"], skip={"enabled"})
        if args.videos:
            cmd.extend(["--videos", args.videos])
        run_script("pulse fitting", "analyze_fullvideo_pulse.py", cmd, args.dry_run)

    if "cycle_qc" in stages:
        run_script("cycle-level QC", "postprocess_pulse_cycle_qc.py", [
            "--rows", rows,
            "--cycles", cycles,
            "--output-dir", results / "pulse_analysis" / "cycle_qc",
        ], args.dry_run)

    if "plots" in stages:
        run_script("dilation time-series plots", "plot_batch_dilation_timeseries.py", [
            "--rows", rows,
            "--cycles", cycles_qc,
            "--protocol-json", analysis_protocol,
            "--output-dir", results / "dilation_timeseries",
        ], args.dry_run)

    if "audit" in stages:
        run_script("optimization audit", "audit_batch_optimization.py", [
            "--rows", rows,
            "--cycles", cycles_qc,
            "--protocol-json", analysis_protocol,
            "--axis-guides", results / "axis_guides" / "wall_echo_axis_guides.json",
            "--batch-validation", config / "batch_validation.csv",
            "--dilation-index", results / "dilation_timeseries" / "batch_dilation_timeseries_index.csv",
            "--output-dir", results / "optimization_audit",
        ], args.dry_run)

    if "review" in stages:
        review_cfg = cfg["review_pack"]
        consensus = results / "axis_fullvideo" / "wall_echo_axis_fullvideo_consensus.csv"
        cmd = [
            "--out-dir", results / "weird_frame_review",
            "--consensus", consensus,
            "--qtime-dir", results / "axis_fullvideo" / "qtime_matrices",
            "--setup-json", setup,
            "--prompt-config", prompt,
            "--axis-guides", results / "axis_guides" / "wall_echo_axis_guides.json",
            "--manifest", manifest,
            "--audit-summary", results / "optimization_audit" / "optimization_audit_video_summary.csv",
            "--audit-cases", results / "optimization_audit" / "optimization_audit_review_cases.csv",
            "--video-root", source_root,
        ]
        add_config_options(cmd, review_cfg, skip={"enabled"})
        if args.videos:
            # Full video names, not substrings, are accepted here. Comma input is split.
            names = [x.strip() for x in args.videos.split(",") if x.strip()]
            if names:
                cmd.extend(["--videos", *names])
        run_script("weird-frame review pack", "review_batch_weird_frames.py", cmd, args.dry_run)

    state = {
        "stages_requested": stages,
        "source_root": str(source_root),
        "analysis_protocol": str(analysis_protocol),
        "config": cfg,
        "dry_run": bool(args.dry_run),
    }
    if not args.dry_run:
        write_json(results / "pipeline_state.json", state)
    print(f"\nPipeline finished. Results: {results}")
    return 0


def cmd_create_example(args: argparse.Namespace) -> int:
    src = PACKAGE_DIR / "bundled_examples" / "day1_cutoff"
    if not src.exists():
        # Source-checkout fallback for development trees.
        src = REPO_ROOT / "examples" / "day1_cutoff"
    if not src.exists():
        raise SystemExit(f"packaged example not found: {src}")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"output directory is not empty: {out} (use --force to copy anyway)")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out, dirs_exist_ok=True)
    # Project paths intentionally live inside the copied example, so it is portable.
    write_json(out / "project.json", {
        "schema_version": 1,
        "created_by": "ultrasound-vasculAI example",
        "video_dir": str(out / "videos"),
        "source_root": str(out / "videos"),
        "notes": "Pre-clicked small real example video redistributed with permission for software demonstration.",
    })
    print(f"Example project created: {out}")
    print(f"Run: uvai run --project {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Package stages: {STAGES_DIR}")
    missing = []
    for mod in ["numpy", "pandas", "scipy", "cv2", "matplotlib", "PIL"]:
        try:
            m = __import__(mod)
            print(f"{mod}: ok {getattr(m, '__version__', '')}")
        except Exception as e:
            missing.append((mod, str(e)))
            print(f"{mod}: MISSING ({e})")
    if args.project:
        project = args.project.resolve()
        meta, cfg = load_project(project)
        print(f"project: {project}")
        print(f"source_root: {meta.get('source_root')}")
        for name in ["wall_echo_setup_batch.json", "prompt_config_batch.json", "experiment_manifest_batch.csv", "pump_protocol_batch.json"]:
            print(f"config/{name}: {'ok' if (project/'config'/name).exists() else 'missing'}")
    return 1 if missing else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uvai", description="ultrasound-vasculAI semi-automated vessel wall-tracking pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    x = sub.add_parser("init", help="scan videos and create the interactive setup package")
    x.add_argument("--video-dir", type=Path, required=True, help="directory containing *_converted.mp4 files")
    x.add_argument("--project", type=Path, required=True)
    x.add_argument("--source-root", type=Path, default=None, help="root for resolving manifest video paths; default video-dir")
    x.add_argument("--frames-per-video", type=int, default=3)
    x.add_argument("--fractions", default="0.2,0.5,0.8")
    x.add_argument("--max-videos", type=int, default=0)
    x.set_defaults(func=cmd_init)

    x = sub.add_parser("serve-setup", help="serve the interactive transect-placement HTML locally")
    x.add_argument("--project", type=Path, required=True)
    x.add_argument("--port", type=int, default=8777)
    x.set_defaults(func=cmd_serve_setup)

    x = sub.add_parser("finalize", help="convert exported endpoint clicks into tracking configs")
    x.add_argument("--project", type=Path, required=True)
    x.add_argument("--setup-json", type=Path, default=None)
    x.add_argument("--crop-margin-x", type=float, default=45.0)
    x.add_argument("--crop-margin-y", type=float, default=50.0)
    x.add_argument("--legacy-margin", type=float, default=35.0)
    x.add_argument("--fractions", default="0.2,0.5,0.8")
    x.set_defaults(func=cmd_finalize)

    x = sub.add_parser("run", help="run the analysis pipeline after setup finalization")
    x.add_argument("--project", type=Path, required=True)
    x.add_argument("--source-root", type=Path, default=None)
    x.add_argument("--stages", default="", help=f"comma-separated subset of: {','.join(STAGE_ORDER)}")
    x.add_argument("--videos", default="", help="comma-separated video substrings for full-video/downstream stages")
    x.add_argument("--max-analysed-frames", type=int, default=0, help="debug/smoke-test cap for full-video tracking")
    x.add_argument("--set", action="append", default=[], help="override config as section.key=value; repeatable")
    x.add_argument("--no-motion-qc", action="store_true", help="stop after raw full-video tracking")
    x.add_argument("--skip-frame-motion", action="store_true", help="compute width QC but skip video phase-correlation motion estimation")
    x.add_argument("--no-pump-inference", "--no-pulse-rate-detection", dest="no_pump_inference", action="store_true", help="use reviewed/filename-inferred protocol without spectral rpm/pulse-rate detection")
    x.add_argument("--no-pulse-analysis", action="store_true", help="disable pulse-curve fitting and downstream pulse outputs")
    x.add_argument("--no-cycle-qc", action="store_true")
    x.add_argument("--no-plots", action="store_true")
    x.add_argument("--no-audit", action="store_true")
    x.add_argument("--no-review-pack", action="store_true")
    x.add_argument("--dry-run", action="store_true")
    x.set_defaults(func=cmd_run)

    x = sub.add_parser("create-example", help="copy the small preconfigured real-video example project")
    x.add_argument("--output", type=Path, required=True)
    x.add_argument("--force", action="store_true")
    x.set_defaults(func=cmd_create_example)

    x = sub.add_parser("validate", help="check dependencies and optionally a project configuration")
    x.add_argument("--project", type=Path, default=None)
    x.set_defaults(func=cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
