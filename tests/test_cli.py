import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ultrasound_vasculai.cli import (  # noqa: E402
    DEFAULT_CONFIG,
    apply_overrides,
    build_parser,
    deep_merge,
)


def test_parser_has_expected_commands():
    parser = build_parser()
    help_text = parser.format_help()
    for cmd in ["init", "serve-setup", "finalize", "run", "create-example", "validate"]:
        assert cmd in help_text


def test_deep_merge_preserves_defaults():
    merged = deep_merge(DEFAULT_CONFIG, {"tracking": {"search_radius_px": 18}})
    assert merged["tracking"]["search_radius_px"] == 18
    assert merged["tracking"]["time_stride"] == DEFAULT_CONFIG["tracking"]["time_stride"]
    assert merged["motion_qc"]["enabled"] is True


def test_apply_overrides_types():
    cfg = deep_merge(DEFAULT_CONFIG, {})
    cfg = apply_overrides(cfg, [
        "tracking.search_radius_px=18.5",
        "motion_qc.skip_motion=true",
        "review_pack.max_panels=5",
    ])
    assert cfg["tracking"]["search_radius_px"] == 18.5
    assert cfg["motion_qc"]["skip_motion"] is True
    assert cfg["review_pack"]["max_panels"] == 5
