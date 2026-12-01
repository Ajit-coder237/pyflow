"""Smoke test for the Streamlit MLlib demonstration workflow."""

import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from ml_workbench import run_random_forest_demo


def test_live_random_forest_demo_runs_preflight_and_distributed_training():
    result = run_random_forest_demo(rows=200, workers=2, n_estimators=8, max_depth=5)

    assert result["training_summary"]["trees"] == 8
    assert result["training_summary"]["training_tasks"] == 8
    assert result["training_summary"]["workers"] == 2
    assert result["execution_mode"] == "process workers"
    assert result["preflight_report"].sizing_verdict == "OPTIMAL"
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    assert len(result["predictions"]) == 20
