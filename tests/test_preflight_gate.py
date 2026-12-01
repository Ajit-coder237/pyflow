"""Execution-gate tests for PyFlow's deterministic preflight policy."""

import pytest

from pyflow import (
    DataFrame,
    Executor,
    PreflightBlockedError,
    PyFlowConfig,
)
from pyflow.preflight import PreflightReport
from helpers import write_csv


def _source(tmp_path):
    path = write_csv(
        str(tmp_path / "gate.csv"),
        ["id", "value"],
        [[index, index * 2] for index in range(100)],
    )
    return DataFrame.read_csv(path)


def test_static_preflight_blocks_missing_columns_before_scheduler_submission(tmp_path, monkeypatch):
    source = _source(tmp_path)
    invalid = source.select("missing")
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        preflight_enabled=True,
        preflight_sample_fraction=0.0,
        preflight_require_sizing=False,
    )
    engine = Executor(config=config)

    def reject_submission(*_args, **_kwargs):
        raise AssertionError("preflight must block before scheduler submission")

    monkeypatch.setattr(engine.scheduler, "run", reject_submission)
    try:
        with pytest.raises(PreflightBlockedError) as caught:
            invalid.collect(engine)
        assert any("missing column" in item for item in caught.value.blockers)
        assert caught.value.report.blocking_issues
    finally:
        engine.close()


def test_sampled_preflight_blocks_when_memory_budget_is_too_small(tmp_path):
    source = _source(tmp_path)
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        memory_budget_bytes=1,
        preflight_enabled=True,
        preflight_sample_fraction=0.1,
        preflight_require_sizing=True,
    )
    engine = Executor(config=config)
    try:
        with pytest.raises(PreflightBlockedError) as caught:
            engine.count(source._plan)
        assert caught.value.report.sizing_verdict == "TOO_SMALL"
    finally:
        engine.close()


def test_uncertain_sizing_is_blocked_by_default_policy(tmp_path, monkeypatch):
    source = _source(tmp_path)
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        preflight_enabled=True,
        preflight_sample_fraction=0.0,
        preflight_require_sizing=False,
        preflight_block_on_uncertain=True,
    )
    engine = Executor(config=config)
    report = PreflightReport(sizing_verdict="UNCERTAIN")
    monkeypatch.setattr(engine, "preflight", lambda _root: report)

    try:
        with pytest.raises(PreflightBlockedError, match="too uncertain"):
            engine.count(source._plan)
    finally:
        engine.close()


def test_execution_gate_is_opt_in_for_backward_compatibility(tmp_path):
    source = _source(tmp_path)
    config = PyFlowConfig(n_workers=1, use_processes=False)
    engine = Executor(config=config)
    try:
        assert engine.count(source._plan) == 100
    finally:
        engine.close()


def test_preflight_configuration_validation():
    with pytest.raises(ValueError, match="preflight_sample_fraction"):
        PyFlowConfig(preflight_sample_fraction=1.1)
    with pytest.raises(TypeError, match="preflight_enabled"):
        PyFlowConfig(preflight_enabled=1)


def test_missing_source_is_blocked_without_attempting_sample_reads(tmp_path):
    missing = DataFrame.read_csv(str(tmp_path / "does-not-exist.csv"))
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        preflight_enabled=True,
        preflight_sample_fraction=0.1,
        preflight_require_sizing=False,
    )
    engine = Executor(config=config)
    try:
        with pytest.raises(PreflightBlockedError) as caught:
            engine.count(missing._plan)
        assert any("Could not inspect CSV header" in item for item in caught.value.blockers)
    finally:
        engine.close()


def test_preflight_cache_invalidates_when_source_schema_changes(tmp_path):
    source_path = write_csv(
        str(tmp_path / "mutable.csv"),
        ["id", "value"],
        [[1, 10], [2, 20]],
    )
    frame = DataFrame.read_csv(source_path).select("value")
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        preflight_enabled=True,
        preflight_sample_fraction=0.0,
        preflight_require_sizing=False,
    )
    engine = Executor(config=config)
    try:
        initial = engine.preflight(frame._plan)
        assert not initial.blocking_issues
        with open(source_path, "w", encoding="utf-8", newline="") as changed:
            changed.write("id,other\\n1,100\\n2,200\\n")
        with pytest.raises(PreflightBlockedError, match="missing column"):
            engine.count(frame._plan)
    finally:
        engine.close()
