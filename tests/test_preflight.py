"""Static preflight plan and UDF inspection tests."""

import json
import sys
import types
from unittest.mock import Mock, patch

import pytest

import pyflow.preflight as preflight_module
from pyflow import DataFrame, PreflightReport, PyFlowConfig
from pyflow.ai_auditor import build_audit_prompt, run_ai_audit
from pyflow.executor import Executor
from pyflow.plan import GroupByAggregate, Join, Repartition, ScanCSV, Sort
from pyflow.preflight import analyze_plan_static, inspect_udf_callable
from helpers import write_csv


def _clean_udf(columns):
    return columns["value"]


def _identity_map(rows):
    return rows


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
    assert any(
        "Sort has no explicit upstream Repartition" in warning for warning in report.warnings
    )

    topn = DataFrame.read_csv(left_path).sort("value").limit(1).preflight()
    topn_stage = next(stage for stage in topn.stages if "TopN" in stage["operators"])
    assert topn_stage["sort_risk"]
    assert not any(
        "Sort has no explicit upstream Repartition" in warning for warning in topn.warnings
    )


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
    assert any("open() is called outside a with context manager" in issue for issue in open_issues)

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
        str(tmp_path / "sample.csv"),
        ["key", "value"],
        [[index, index * 2] for index in range(100)],
    )
    report = DataFrame.read_csv(source_path).preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=2,
            use_processes=False,
            memory_budget_bytes=64 << 20,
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
        str(tmp_path / "sizing.csv"),
        ["value"],
        [[index] for index in range(100)],
    )
    df = DataFrame.read_csv(source_path)
    too_small = df.preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=1,
            use_processes=False,
            memory_budget_bytes=128,
            scan_split_bytes=1 << 20,
        ),
    )
    over_provisioned = df.preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=8,
            use_processes=False,
            memory_budget_bytes=1 << 30,
            scan_split_bytes=1 << 20,
        ),
    )

    assert too_small.sizing_verdict == "TOO_SMALL"
    assert over_provisioned.sizing_verdict == "OVER_PROVISIONED"


def test_sample_preflight_reports_join_fanout(tmp_path):
    left_path = write_csv(
        str(tmp_path / "fanout-left.csv"),
        ["key", "left_value"],
        [[1, index] for index in range(100)],
    )
    right_path = write_csv(
        str(tmp_path / "fanout-right.csv"),
        ["key", "right_value"],
        [[1, index] for index in range(100)],
    )
    left, right = DataFrame.read_csv(left_path), DataFrame.read_csv(right_path)
    report = left.join(right, on="key").preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=2,
            use_processes=False,
            memory_budget_bytes=64 << 20,
            scan_split_bytes=1 << 20,
        ),
    )

    assert report.sample_rows_in == 20
    assert report.sample_rows_out == 100
    assert report.sample_fanout_ratio == 5.0
    assert report.sizing_verdict == "OPTIMAL"


def test_auto_config_recommends_a_valid_configuration(tmp_path, monkeypatch):
    source_path = write_csv(
        str(tmp_path / "auto-config.csv"),
        ["key", "value"],
        [[index % 5, index] for index in range(200)],
    )
    df = DataFrame.read_csv(source_path)

    config = df.auto_config(available_ram_gb=1.0, n_workers=2, sample_fraction=0.1)

    assert isinstance(config, PyFlowConfig)
    assert config.n_workers == 2
    assert config.memory_budget_bytes is not None
    assert config.memory_budget_bytes <= int(0.75 * (1 << 30))
    assert config.broadcast_threshold_bytes >= 0
    assert config.chunk_size >= 1
    assert df.last_preflight_report is not None
    assert df.last_preflight_report.recommended_config is config
    assert "Recommended config:" in df.last_preflight_report.summary()
    assert config.memory_budget_bytes >= (1.5 * df.last_preflight_report.estimated_peak_range[1])
    assert df.preflight(sample_fraction=0.1, config=config).sizing_verdict == "OPTIMAL"

    monkeypatch.setattr("pyflow.preflight.os.cpu_count", lambda: 3)
    default_workers_config = df.auto_config(available_ram_gb=1.0, sample_fraction=0.1)
    assert default_workers_config.n_workers == 3


def test_low_cardinality_groupby_scales_below_narrow_map(tmp_path):
    source_path = write_csv(
        str(tmp_path / "cardinality.csv"),
        ["key", "value"],
        [[index % 4, index] for index in range(1_000)],
    )
    source = DataFrame.read_csv(source_path)
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        memory_budget_bytes=64 << 20,
        scan_split_bytes=1 << 20,
    )

    map_report = source.map(_identity_map).preflight(sample_fraction=0.1, config=config)
    groupby_report = (
        source.groupby("key")
        .agg(total=("value", "sum"))
        .preflight(sample_fraction=0.1, config=config)
    )

    assert map_report.estimated_peak_bytes is not None
    assert groupby_report.estimated_peak_bytes is not None
    assert groupby_report.estimated_peak_bytes < map_report.estimated_peak_bytes


def test_sample_preflight_disables_telemetry(tmp_path):
    source_path = write_csv(
        str(tmp_path / "preflight.csv"), ["value"], [[index] for index in range(10)]
    )
    telemetry_path = tmp_path / "preflight" / "events.jsonl"
    report = DataFrame.read_csv(source_path).preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(
            n_workers=1,
            use_processes=False,
            telemetry_path=str(telemetry_path),
        ),
    )

    assert report.sample_rows_in == 1
    assert not telemetry_path.exists()


def test_preflight_stats_uses_full_plan_cardinality(tmp_path, monkeypatch):
    source_path = write_csv(
        str(tmp_path / "stats-preflight.csv"),
        ["key", "value"],
        [[index, index] for index in range(100)],
    )
    original = preflight_module._full_plan_ndv
    calls = []

    def observe_full_stats(executor, plan, keys):
        calls.append(tuple(keys))
        return original(executor, plan, keys)

    monkeypatch.setattr(preflight_module, "_full_plan_ndv", observe_full_stats)
    report = (
        DataFrame.read_csv(source_path)
        .groupby("key")
        .agg(total=("value", "sum"))
        .preflight(sample_fraction=0.1, stats=True)
    )

    assert calls == [("key",)]
    assert report.estimated_peak_bytes is not None
    assert report.estimated_peak_range is not None


def test_worker_rss_fallback_is_reported(tmp_path, monkeypatch):
    source_path = write_csv(
        str(tmp_path / "rss-fallback.csv"),
        ["value"],
        [[index] for index in range(100)],
    )
    monkeypatch.setattr(preflight_module, "_idle_worker_baseline", lambda: (30 << 20, False))
    report = DataFrame.read_csv(source_path).preflight(
        sample_fraction=0.1,
        config=PyFlowConfig(n_workers=1, use_processes=True),
    )

    assert report.worker_baseline_bytes == 30 << 20
    assert report.estimated_rss_bytes == report.estimated_peak_bytes + (30 << 20)
    assert any("using the documented 30 MB" in warning for warning in report.warnings)


def test_execution_telemetry_writes_success_and_failure_jsonl(tmp_path):
    left_path, right_path = _write_inputs(tmp_path)
    telemetry_path = tmp_path / "nested" / "runs.jsonl"
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        telemetry_path=str(telemetry_path),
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
    assert [record["status"] for record in records] == ["SUCCESS", "SUCCESS", "FAILED"]
    assert records[0]["operators"]["Join"] == 1
    assert records[0]["join_strategies"] == ["broadcast"]
    assert records[0]["rows_out"] == 1
    assert records[1]["rows_out"] == 2
    assert records[2]["rows_out"] == 0
    for record in records:
        assert {
            "timestamp",
            "operators",
            "join_strategies",
            "spill_bytes",
            "spill_count",
            "task_wall_max",
            "task_wall_sum",
            "num_workers",
            "task_budget",
        } <= record.keys()


def test_telemetry_none_creates_no_file_and_path_is_validated(tmp_path):
    source_path, _ = _write_inputs(tmp_path)
    path = tmp_path / "unused.jsonl"
    with Executor(config=PyFlowConfig(n_workers=1, use_processes=False)) as engine:
        DataFrame.read_csv(source_path).collect(engine)
    assert not path.exists()

    with pytest.raises(ValueError, match="jsonl"):
        PyFlowConfig(telemetry_path=str(tmp_path / "events.txt"))


def test_ai_audit_import_error_explains_optional_install():
    report = PreflightReport()
    expected = (
        'Optional AI dependencies are not installed. Install them with: pip install "pyflow[ai]"'
    )

    with patch.dict(sys.modules, {"transformers": None}):
        with pytest.raises(ImportError, match="pip install") as exc_info:
            run_ai_audit(report)
    assert str(exc_info.value) == expected

    transformers = types.ModuleType("transformers")
    transformers.pipeline = Mock()
    with patch.dict(sys.modules, {"torch": None, "transformers": transformers}):
        with pytest.raises(ImportError) as exc_info:
            run_ai_audit(report)
    assert str(exc_info.value) == expected


def test_build_audit_prompt_includes_report_and_udf_evidence():
    report = PreflightReport(
        stages=[
            {
                "stage_id": 2,
                "operators": ["ScanCSV", "Join"],
                "shuffle_risk": True,
                "sort_risk": False,
                "outer_join_risk": False,
            }
        ],
        warnings=["Join has no keys and forms a Cartesian product."],
        blocking_issues=["Project references missing column(s): customer_id."],
        additional_estimates={"random_forest_training_peak_bytes": 123456},
        udf_issues=["worker UDF imports heavyweight module 'pandas'."],
        sizing_verdict="TOO_SMALL",
        estimated_peak_bytes=10 << 20,
        estimated_peak_range=(10 << 20, 40 << 20),
        task_budget_bytes=2 << 20,
        num_workers=2,
    )

    prompt = build_audit_prompt(report, ["def transform(row):\n    return row['value']"])

    assert "Stage 2: ScanCSV -> Join" in prompt
    assert "Cartesian product" in prompt
    assert "Deterministic blocking issues:" in prompt
    assert "missing column(s): customer_id" in prompt
    assert "random_forest_training_peak_bytes" in prompt
    assert "TOO_SMALL" in prompt
    assert "Projected peak memory: 10.0 MB total" in prompt
    assert "task budget: 2.0 MB per worker" in prompt
    assert "Estimate range confidence: 33%" in prompt
    assert "def transform(row)" in prompt


def test_summary_confidence_is_derived_from_estimate_range_width():
    report = PreflightReport(
        estimated_peak_bytes=200,
        estimated_peak_range=(100, 400),
    )

    assert "Estimate range confidence: 33%" in report.summary()
    assert "Completion confidence:" not in report.summary()


def test_run_ai_audit_uses_bounded_mocked_local_pipeline():
    report = PreflightReport(stages=[])
    generator = Mock(
        return_value=[
            {
                "generated_text": [
                    {
                        "role": "assistant",
                        "content": "Use a selective join key.",
                    }
                ]
            }
        ]
    )
    generator.tokenizer = types.SimpleNamespace(chat_template="qwen-chat-template")
    transformers = types.ModuleType("transformers")
    transformers.pipeline = Mock(return_value=generator)
    torch = types.ModuleType("torch")

    with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
        insights = run_ai_audit(report, model_id="test/local-model")

    assert insights.startswith("Use a selective join key.")
    assert "Authoritative Preflight status: sizing verdict=STATIC_ONLY" in insights
    transformers.pipeline.assert_called_once_with("text-generation", model="test/local-model")
    messages = generator.call_args.args[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Deterministic Preflight owns all severity labels" in messages[0]["content"]
    assert "never change the sizing verdict" in messages[0]["content"]
    assert generator.call_args.kwargs["max_new_tokens"] == 220
    assert generator.call_args.kwargs["do_sample"] is False
    assert generator.call_args.kwargs["return_full_text"] is False


def test_run_ai_audit_falls_back_to_text_and_strips_echoed_prompt():
    class PlainTextGenerator:
        def __call__(self, prompt, **kwargs):
            self.prompt = prompt
            self.kwargs = kwargs
            return [{"generated_text": prompt + "\n\n- Adjust the memory budget."}]

    generator = PlainTextGenerator()
    transformers = types.ModuleType("transformers")
    transformers.pipeline = Mock(return_value=generator)
    torch = types.ModuleType("torch")

    with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
        insights = run_ai_audit(PreflightReport())

    assert insights.startswith("- Adjust the memory budget.")
    assert "Authoritative Preflight status: sizing verdict=STATIC_ONLY" in insights
    assert generator.prompt.startswith("You are PyFlow's distributed query engine advisor.")
    assert generator.kwargs["max_new_tokens"] == 220
    assert generator.kwargs["return_full_text"] is False


def test_preflight_ai_audit_populates_report_and_summary(tmp_path):
    source_path, _ = _write_inputs(tmp_path)
    df = DataFrame.read_csv(source_path).map(_clean_udf)
    config = PyFlowConfig(n_workers=2, memory_budget_bytes=8 << 20)
    with patch(
        "pyflow.ai_auditor.run_ai_audit",
        return_value="Use a selective filter before materialization.",
    ) as audit:
        report = df.preflight(ai_audit=True, config=config)

    assert report.ai_insights.startswith("Use a selective filter before materialization.")
    assert "Authoritative Preflight status:" in report.ai_insights
    assert "AI Insights:" in report.summary()
    assert report.ai_insights in report.summary()
    audit.assert_called_once()
    assert audit.call_args.kwargs["model_id"] == config.ai_model_id
    assert any("_clean_udf" in snippet for snippet in audit.call_args.kwargs["udf_sources"])


def test_ai_model_id_must_be_non_empty():
    with pytest.raises(ValueError, match="ai_model_id"):
        PyFlowConfig(ai_model_id="")
    with pytest.raises(ValueError, match="ai_model_id"):
        PyFlowConfig(ai_model_id="  ")


@pytest.mark.parametrize("fraction", [-0.01, 1.01, 10**100, float("nan"), float("inf")])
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
