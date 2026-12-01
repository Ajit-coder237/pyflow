import random

import pytest

from pyflow import DataFrame, PyFlowConfig, PreflightReport
from pyflow.stats import HyperLogLog, gee_ndv


def test_gee_ndv_bounds_and_point_for_sampled_singletons():
    low, point, high = gee_ndv([f"key-{index}" for index in range(10)], 100)

    assert low == 10
    assert point == pytest.approx(10 * (100 / 10) ** 0.5)
    assert high == 100


def test_gee_ndv_uses_repeated_values_and_handles_empty_sample():
    assert gee_ndv(["a", "a", "b", "b", "c", "c"], 12) == (3, 3.0, 3)
    assert gee_ndv([], 20) == (0, 0.0, 20)


def test_gee_ndv_bounds_cover_representative_distributions():
    rng = random.Random(2431)
    distributions = {
        "uniform": [value for value in range(100) for _ in range(10)],
        "zipf": rng.choices(range(1, 101), weights=[1 / value for value in range(1, 101)], k=1_000),
        "all_distinct": list(range(1_000)),
        "all_same": [1] * 1_000,
    }

    for values in distributions.values():
        true_ndv = len(set(values))
        covered = 0
        for _ in range(100):
            low, _point, high = gee_ndv(rng.sample(values, 300), len(values))
            covered += low <= true_ndv <= high
        assert covered >= 95


@pytest.mark.parametrize("values", [[], ["only"] * 20, list(range(20))])
def test_hll_handles_tiny_cardinalities(values):
    sketch = HyperLogLog()
    for value in values:
        sketch.add(value)

    assert sketch.count() == len(set(values))


def test_hll_error_is_below_four_percent_for_large_cardinality():
    sketch = HyperLogLog()
    for value in range(100_000):
        sketch.add(value)

    assert abs(sketch.count() - 100_000) / 100_000 < 0.04


def test_hll_rejects_unsupported_values():
    sketch = HyperLogLog()
    with pytest.raises(TypeError, match="supports only"):
        sketch.add({"not": "hashable"})


def test_dataframe_stats_scans_only_requested_columns(tmp_path):
    source = tmp_path / "stats.csv"
    source.write_text(
        "id,group,unused\n1,a,x\n2,a,y\n3,b,z\n4,,q\n",
        encoding="utf-8",
    )
    df = DataFrame.read_csv(str(source), config=PyFlowConfig(n_workers=1, use_processes=False))

    assert df.stats(["group"]) == {"group": 2}
    assert df.stats(["group"], approx=False) == {"group": 2}


def test_preflight_report_formats_peak_range_and_rss():
    report = PreflightReport(
        sizing_verdict="UNCERTAIN",
        estimated_peak_bytes=1_000,
        estimated_peak_range=(500, 2_000),
        dominant_component="aggregation state",
        component_breakdown={"aggregation state": 1_000},
        worker_baseline_bytes=30 << 20,
        estimated_rss_bytes=(30 << 20) + 1_000,
    )

    summary = report.summary()
    assert "Sizing verdict: UNCERTAIN" in summary
    assert "range 500 B - 2.0 KB" in summary
    assert "Dominant component: aggregation state" in summary
    assert "Estimated peak RSS:" in summary
