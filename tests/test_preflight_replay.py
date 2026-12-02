"""Replay the Kaggle S0.1 workload and verify optimizer equivalence."""

import csv
import json
import sys
import tracemalloc
import types

import pytest

from pyflow import DataFrame, PyFlowConfig
from pyflow.executor import Executor


_ORDERS = 200_000
_HOT_ROWS = 129_376
_USERS = 5_000


def _risky_transform(row):
    import pandas

    _ = pandas
    return row


@pytest.fixture(scope="module")
def replay_inputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("preflight-replay")
    orders_path = directory / "orders.csv"
    users_path = directory / "users.csv"

    with orders_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["order_id", "user_id", "amount"])
        for index in range(_ORDERS):
            user_id = 1 if index < _HOT_ROWS else 2 + (index % (_USERS - 1))
            writer.writerow([index, user_id, 10 + (index * 37) % 990])

    with users_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["user_id", "region"])
        writer.writerows((user_id, f"region-{user_id % 10}") for user_id in range(1, _USERS + 1))

    return str(orders_path), str(users_path)


def _replay_plan(paths, config):
    orders_path, users_path = paths
    orders = DataFrame.read_csv(orders_path, config=config)
    users = DataFrame.read_csv(users_path, config=config)
    orders = orders.map(_risky_transform)
    return (
        orders.join(users, on="user_id", how="outer")
        .groupby("region")
        .agg(total=("amount", "sum"), order_count=("*", "count"))
        .sort("total", ascending=False)
        .limit(10)
    )


def _measure_heap_peak(dataframe, config):
    with Executor(config=config) as executor:
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            rows = dataframe.collect(executor)
            _current, peak = tracemalloc.get_traced_memory()
            return max(0, peak - baseline), rows
        finally:
            tracemalloc.stop()


def _sorted_rows(rows):
    return sorted(json.dumps(row, sort_keys=True) for row in rows)


def test_kaggle_replay_sizing_and_auto_config(replay_inputs, monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", types.ModuleType("pandas"))
    base_config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        chunk_size=10_000,
        scan_split_bytes=4 << 20,
        broadcast_threshold_bytes=8 << 20,
    )
    dataframe = _replay_plan(replay_inputs, base_config)
    actual_peak, _rows = _measure_heap_peak(dataframe, base_config)

    low_budget_reports = [
        dataframe.preflight(
            sample_fraction=fraction,
            config=base_config.copy(memory_budget_bytes=8 << 20),
        )
        for fraction in (0.01, 0.02, 0.05)
    ]
    assert all(report.sizing_verdict in {"TOO_SMALL", "UNCERTAIN"} for report in low_budget_reports)
    assert low_budget_reports[1].sample_rows_in == 4_000 + _USERS

    estimates = [report.estimated_peak_bytes for report in low_budget_reports]
    assert max(estimates) <= 1.35 * min(estimates), [
        (report.estimated_peak_bytes, report.component_breakdown, report.estimated_peak_range)
        for report in low_budget_reports
    ]

    middle_budget = dataframe.preflight(
        sample_fraction=0.02,
        config=base_config.copy(memory_budget_bytes=64 << 20),
    )
    assert middle_budget.sizing_verdict in {"OPTIMAL", "UNCERTAIN"}
    low, high = middle_budget.estimated_peak_range
    assert (
        low <= actual_peak <= high or 0.5 <= middle_budget.estimated_peak_bytes / actual_peak <= 2.0
    )

    # The memory budget controls the verdict, not the unconstrained workload
    # demand estimate. Changing only the budget must not materially change the
    # calibration or modeled peak for the same plan and sample fraction.
    budget_sweep = [
        dataframe.preflight(
            sample_fraction=0.02,
            config=base_config.copy(memory_budget_bytes=budget_mib << 20),
        )
        for budget_mib in (8, 16, 32, 128)
    ]
    estimates = [report.estimated_peak_bytes for report in budget_sweep]
    assert max(estimates) <= 1.35 * min(estimates), [
        (
            report.task_budget_bytes,
            report.estimated_peak_bytes,
            report.component_breakdown,
            report.estimated_peak_range,
        )
        for report in budget_sweep
    ]
    component_keys = [set(report.component_breakdown) for report in budget_sweep]
    assert all(keys == component_keys[0] for keys in component_keys)

    dataframe.auto_config(available_ram_gb=4.0, n_workers=1, sample_fraction=0.02)
    recommendation = dataframe.last_preflight_report.recommended_config.memory_budget_bytes
    assert recommendation <= 8 * actual_peak


def test_kaggle_replay_optimizer_preserves_sorted_rows(replay_inputs, monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", types.ModuleType("pandas"))
    common = dict(
        n_workers=1,
        use_processes=False,
        chunk_size=10_000,
        scan_split_bytes=4 << 20,
        broadcast_threshold_bytes=8 << 20,
    )
    baseline_config = PyFlowConfig(**common, predicate_pushdown=False)
    optimized_config = PyFlowConfig(**common, predicate_pushdown=True)

    with Executor(config=baseline_config) as baseline:
        baseline_rows = _replay_plan(replay_inputs, baseline_config).collect(baseline)
    with Executor(config=optimized_config) as optimized:
        optimized_rows = _replay_plan(replay_inputs, optimized_config).collect(optimized)

    assert _sorted_rows(baseline_rows) == _sorted_rows(optimized_rows)
