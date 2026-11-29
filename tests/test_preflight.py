"""Static preflight plan and UDF inspection tests."""
import json

import pytest

from pyflow import DataFrame, PreflightReport, PyFlowConfig
from pyflow.executor import Executor
from pyflow.plan import GroupByAggregate, Join, Repartition, ScanCSV, Sort
from pyflow.preflight import analyze_plan_static, inspect_udf_callable
from helpers import write_csv


def _clean_udf(columns):
    return columns["value"]


def _heavy_import_udf(columns):
    import pandas

    return pandas, columns


def _bare_open_udf(columns):
    handle = open("not-created.csv")
    return handle, columns


def _network_udf(columns):
    import requests
    import subprocess

    requests.get("https://example.invalid")
    subprocess.run(["echo", "preflight"])
    return columns


def _write_inputs(tmp_path):
    left = write_csv(str(tmp_path / "left.csv"), ["key", "value"], [[1, 10], [2, 20]])
    right = write_csv(str(tmp_path / "right.csv"), ["key", "label"], [[1, "one"]])
    return left, right


def test_stage_decomposition_splits_at_shuffle_and_sort_boundaries(tmp_path):
    left_path, right_path = _write_inputs(tmp_path)
    plan = Join(
        GroupByAggregate(
            Repartition(Sort(ScanCSV(left_path), ["value"], num_partitions=2), 3),
            ["key"],
            [("total", "value", "sum")],
            3,
        ),
        ScanCSV(right_path),
        "key",
        "inner",
        3,
    )

    report = analyze_plan_static(plan)

    boundaries = [stage["boundary"] for stage in report.stages if stage["boundary"]]
    assert boundaries == ["Sort", "Repartition", "GroupByAggregate", "Join"]
    assert all(
        dependency < stage["stage_id"]
        for stage in report.stages
        for dependency in stage["depends_on"]
    )
    assert any(stage["shuffle_risk"] for stage in report.stages)
    assert any(stage["sort_risk"] for stage in report.stages)


def test_unbounded_materialization_warning_and_bounded_plans(tmp_path):
    left_path, _ = _write_inputs(tmp_path)
    source = DataFrame.read_csv(left_path)

    unbounded = source.preflight()
    assert any("materialize every input row" in warning for warning in unbounded.warnings)

    bounded_reports = [
        source.limit(1).preflight(),
        source.filter(source["value"] > 0).preflight(),
        source.groupby("key").agg(total=("value", "sum")).preflight(),
    ]
    assert all(
        not any("materialize every input row" in warning for warning in report.warnings)
        for report in bounded_reports
    )


def test_outer_join_and_missing_column_warnings(tmp_path):
    left_path, right_path = _write_inputs(tmp_path)
    left, right = DataFrame.read_csv(left_path), DataFrame.read_csv(right_path)

    for how in ("right", "outer"):
        report = left.join(right, on="key", how=how).preflight()
        assert any("outer-join behavior" in warning for warning in report.warnings)

    missing_project = left.select("absent").preflight()
    assert any(
        "Project references missing column(s): absent" in warning
        for warning in missing_project.warnings
    )

    missing_join_key = left.join(right, on="absent").preflight()
    assert any(
        "Join left input references missing column(s): absent" in warning
        for warning in missing_join_key.warnings
    )


def test_cartesian_join_without_downstream_filter_warns(tmp_path):
    left_path, right_path = _write_inputs(tmp_path)
    left, right = DataFrame.read_csv(left_path), DataFrame.read_csv(right_path)
    plan = Join(left._plan, right._plan, [], "inner", 2)

    report = analyze_plan_static(plan)

    assert any("Cartesian product" in warning for warning in report.warnings)
    filtered = left.join(right, on=[], how="inner").filter(left["value"] > 0).preflight()
    assert any("Join has no keys" in warning for warning in filtered.warnings)
    assert not any("No downstream Filter is present" in warning for warning in filtered.warnings)


def test_sort_without_explicit_partitioning_warns(tmp_path):
    left_path, _ = _write_inputs(tmp_path)
    report = DataFrame.read_csv(left_path).sort("value").preflight()
    assert any("Sort has no explicit upstream Repartition" in warning
               for warning in report.warnings)

    topn = DataFrame.read_csv(left_path).sort("value").limit(1).preflight()
    topn_stage = next(stage for stage in topn.stages if "TopN" in stage["operators"])
    assert topn_stage["sort_risk"]
    assert not any("Sort has no explicit upstream Repartition" in warning
                   for warning in topn.warnings)


def test_inspect_udf_callable_finds_ast_issues():
    assert inspect_udf_callable(_clean_udf) == []
    assert inspect_udf_callable(len) == []
    assert inspect_udf_callable(lambda value: value) == []

    namespace = {}
    exec("def generated_udf(value): return value", namespace)
    assert inspect_udf_callable(namespace["generated_udf"]) == []

    heavy_issues = inspect_udf_callable(_heavy_import_udf)
    assert any("heavyweight module 'pandas'" in issue for issue in heavy_issues)

    open_issues = inspect_udf_callable(_bare_open_udf)
    assert any("open() is called outside a with context manager" in issue
               for issue in open_issues)

    network_issues = inspect_udf_callable(_network_udf)
    assert any("requests.get" in issue for issue in network_issues)
    assert any("subprocess.run" in issue for issue in network_issues)


def test_preflight_api_is_static_and_report_summary_is_readable(tmp_path, monkeypatch):
    left_path, _ = _write_inputs(tmp_path)
    df = DataFrame.read_csv(left_path).map(_heavy_import_udf)

    def reject_execution(*_args, **_kwargs):
        raise AssertionError("preflight must not submit executor tasks")

    monkeypatch.setattr(Executor, "eval", reject_execution)
    report = df.preflight()

    assert isinstance(report, PreflightReport)
    assert report.sizing_verdict == "STATIC_ONLY"
    assert report.estimated_peak_bytes is None
    assert 0.0 <= report.completion_confidence <= 1.0
    assert any("heavyweight module 'pandas'" in issue for issue in report.udf_issues)
    assert "PyFlow Preflight Report" in report.summary()
    assert str(report) == report.summary()


def test_sample_preflight_estimates_memory_and_reports_summary(tmp_path):
    source_path = write_csv(
        str(tmp_path / "sample.csv"), ["key", "value"],
        [[index, index * 2] for index in range(100)],
    )
    report = DataFrame.read_csv(source_path).preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=2, use_processes=False, memory_budget_bytes=64 << 20,
            scan_split_bytes=1 << 20,
        ),
    )

    assert report.sizing_verdict == "OPTIMAL"
    assert report.total_source_rows == 100
    assert report.sample_rows_in == 10
    assert report.sample_rows_out == 10
    assert report.estimated_peak_bytes is not None
    assert "Sample rows: 10 input -> 10 output" in report.summary()
    assert "sample output/input ratio: 1.00x" in report.summary()
    assert "Estimated peak memory:" in report.summary()


def test_sample_preflight_sizing_verdicts(tmp_path):
    source_path = write_csv(
        str(tmp_path / "sizing.csv"), ["value"],
        [[index] for index in range(100)],
    )
    df = DataFrame.read_csv(source_path)
    too_small = df.preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=1, use_processes=False, memory_budget_bytes=128,
            scan_split_bytes=1 << 20,
        ),
    )
    over_provisioned = df.preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=8, use_processes=False, memory_budget_bytes=1 << 30,
            scan_split_bytes=1 << 20,
        ),
    )

    assert too_small.sizing_verdict == "TOO_SMALL"
    assert over_provisioned.sizing_verdict == "OVER_PROVISIONED"


def test_sample_preflight_reports_join_fanout(tmp_path):
    left_path = write_csv(
        str(tmp_path / "fanout-left.csv"), ["key", "left_value"],
        [[1, index] for index in range(100)],
    )
    right_path = write_csv(
        str(tmp_path / "fanout-right.csv"), ["key", "right_value"],
        [[1, index] for index in range(100)],
    )
    left, right = DataFrame.read_csv(left_path), DataFrame.read_csv(right_path)
    report = left.join(right, on="key").preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=2, use_processes=False, memory_budget_bytes=64 << 20,
            scan_split_bytes=1 << 20,
        ),
    )

    assert report.sample_rows_in == 20
    assert report.sample_rows_out == 100
    assert report.sample_fanout_ratio == 5.0
    assert report.sizing_verdict == "OPTIMAL"


def test_preflight_ai_audit_warning_and_disabled_telemetry(tmp_path):
    source_path = write_csv(
        str(tmp_path / "preflight.csv"), ["value"], [[index] for index in range(10)]
    )
    telemetry_path = tmp_path / "preflight" / "events.jsonl"
    report = DataFrame.read_csv(source_path).preflight(
        sample_fraction=0.1,
        ai_audit=True,
        config=PyFlowConfig(
            n_workers=1, use_processes=False, telemetry_path=str(telemetry_path),
        ),
    )

    assert report.sample_rows_in == 1
    assert any("AI auditing is not implemented" in warning for warning in report.warnings)
    assert not telemetry_path.exists()


def test_execution_telemetry_writes_success_and_failure_jsonl(tmp_path):
    left_path, right_path = _write_inputs(tmp_path)
    telemetry_path = tmp_path / "nested" / "runs.jsonl"
    config = PyFlowConfig(
        n_workers=1, use_processes=False, telemetry_path=str(telemetry_path),
        scan_split_bytes=1 << 20,
    )
    left, right = DataFrame.read_csv(left_path), DataFrame.read_csv(right_path)

    with Executor(config=config) as engine:
        rows = left.join(right, on="key").collect(engine)
        assert len(rows) == 1
        assert left.count(engine) == 2
        with pytest.raises(RuntimeError):
            left.select("missing").collect(engine)

    records = [json.loads(line) for line in telemetry_path.read_text().splitlines()]
    assert [record["status"] for record in records] == [
        "SUCCESS", "SUCCESS", "FAILED"
    ]
    assert records[0]["operators"]["Join"] == 1
    assert records[0]["join_strategies"] == ["broadcast"]
    assert records[0]["rows_out"] == 1
    assert records[1]["rows_out"] == 2
    assert records[2]["rows_out"] == 0
    for record in records:
        assert {
            "timestamp", "operators", "join_strategies", "spill_bytes", "spill_count",
            "task_wall_max", "task_wall_sum", "num_workers", "task_budget",
        } <= record.keys()


def test_telemetry_none_creates_no_file_and_path_is_validated(tmp_path):
    source_path, _ = _write_inputs(tmp_path)
    path = tmp_path / "unused.jsonl"
    with Executor(config=PyFlowConfig(n_workers=1, use_processes=False)) as engine:
        DataFrame.read_csv(source_path).collect(engine)
    assert not path.exists()

    with pytest.raises(ValueError, match="jsonl"):
        PyFlowConfig(telemetry_path=str(tmp_path / "events.txt"))


@pytest.mark.parametrize(
    "fraction", [-0.01, 1.01, 10**100, float("nan"), float("inf")]
)
def test_preflight_rejects_invalid_sample_fraction(tmp_path, fraction):
    left_path, _ = _write_inputs(tmp_path)
    with pytest.raises(ValueError, match="sample_fraction"):
        DataFrame.read_csv(left_path).preflight(sample_fraction=fraction)


def test_preflight_rejects_non_numeric_sample_fraction(tmp_path):
    left_path, _ = _write_inputs(tmp_path)
    with pytest.raises(TypeError, match="sample_fraction"):
        DataFrame.read_csv(left_path).preflight(sample_fraction="0.5")


def test_preflight_report_validates_verdict_and_confidence():
    with pytest.raises(ValueError, match="Unsupported sizing verdict"):
        PreflightReport(sizing_verdict="UNKNOWN")
    with pytest.raises(ValueError, match="completion_confidence"):
        PreflightReport(completion_confidence=1.1)
