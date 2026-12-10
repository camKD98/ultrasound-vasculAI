import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = Path(__file__).resolve().parents[1] / "src" / "ultrasound_vasculai" / "stages"
sys.path.insert(0, str(STAGES))

from analyze_modern_results import empty_manual  # noqa: E402


def test_empty_manual_merge_keeps_numeric_nan():
    manual = empty_manual()
    df = pd.DataFrame({"video": ["x"], "condition": ["c"], "slice_1based": [1]})
    merged = df.merge(manual, on=["video", "condition", "slice_1based"], how="left")
    assert np.issubdtype(merged["manual_pct_dev"].dtype, np.floating)
    assert not bool(np.isfinite(merged["manual_pct_dev"]).iloc[0])
