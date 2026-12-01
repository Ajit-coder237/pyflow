import csv
import math
import tracemalloc

from pyflow import DataFrame, PyFlowConfig
from pyflow.executor import Executor
from pyflow.preflight import _sample_csv_pair


def _write_calibration_data(directory, rows=50_000):
    orders_path = directory / "orders.csv"
    users_path = directory / "users.csv"
    with orders_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["order_id", "low_key", "high_key", "user_id", "hot_key", "amount"])
        for index in range(rows):
            writer.writerow(
                [
                    index,
                    index % 8,
                    index,
                    index % 2_000,
                    0 if index < rows * 0.8 else index % 97,
                    index % 997,
                ]
            )
    with users_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["user_id", "segment"])
        writer.writerows((index, f"s{index % 10}") for index in range(2_000))
    skew_path = directory / "skew.csv"
    with skew_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["hot_key", "label"])
        writer.writerows([(0, "hot-a"), (0, "hot-b"), (1, "cold")])
    return str(orders_path), str(users_path), str(skew_path)


def _measure_full_run(dataframe, config):
    engine = Executor(config=config)
    with engine:
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        rows = dataframe.collect(engine)
        _current, peak = tracemalloc.get_traced_memory()
        actual = peak - baseline
        tracemalloc.stop()
    return actual, len(rows)


def test_memory_model_calibration_matrix(tmp_path):
    orders_path, users_path, skew_path = _write_calibration_data(tmp_path)
    orders = DataFrame.read_csv(orders_path)
    users = DataFrame.read_csv(users_path)
    skew = DataFrame.read_csv(skew_path)
    plans = {
        "scan": orders,
        "filter": orders.filter(orders["amount"] > 10),
        "project": orders.select("order_id", "amount"),
        "groupby_low_ndv": orders.groupby("low_key").agg(total=("amount", "sum")),
        "groupby_high_ndv": orders.groupby("high_key").agg(total=("amount", "sum")),
        "broadcast_join": orders.join(users, on="user_id"),
        "shuffle_join": orders.join(users, on="user_id"),
        "sort": orders.sort("amount"),
        "topn": orders.sort("amount").limit(20),
        "distinct": orders.distinct("low_key"),
        "filter_join_groupby": orders.filter(orders["amount"] > 10)
        .join(users, on="user_id")
        .groupby("segment")
        .agg(total=("amount", "sum")),
        "skewed_join": orders.join(skew, on="hot_key"),
    }
    base_config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        scan_split_bytes=4 << 20,
        chunk_size=2_000,
        broadcast_threshold_bytes=8 << 20,
    )
    fractions = (0.01, 0.02, 0.05)
    in_range = point_within_two_x = stable_estimates = 0
    no_false_optimal = True

    for name, dataframe in plans.items():
        config = base_config.copy(
            broadcast_threshold_bytes=0 if name == "shuffle_join" else 8 << 20
        )
        actual, _rows = _measure_full_run(dataframe, config)
        reports = [
            dataframe.preflight(sample_fraction=fraction, config=config) for fraction in fractions
        ]
        assert all(report.estimated_peak_range for report in reports)
        low, high = reports[1].estimated_peak_range
        point = reports[1].estimated_peak_bytes
        in_range += low <= actual <= high
        point_within_two_x += 0.5 <= point / max(1, actual) <= 2.0
        spread = abs(reports[0].estimated_peak_bytes - reports[2].estimated_peak_bytes) / max(
            1, reports[2].estimated_peak_bytes
        )
        stable_estimates += spread <= 0.35

        tight_config = config.copy(memory_budget_bytes=max(1, math.floor(actual * 0.9)))
        tight_report = dataframe.preflight(sample_fraction=0.02, config=tight_config)
        no_false_optimal &= not (
            tight_report.sizing_verdict == "OPTIMAL" and actual > tight_config.memory_budget_bytes
        )

    case_count = len(plans)
    assert in_range >= math.ceil(case_count * 0.85)
    assert point_within_two_x >= math.ceil(case_count * 0.80)
    assert stable_estimates == case_count
    assert no_false_optimal


def test_nested_sample_rows_are_a_subset_of_the_larger_sample(tmp_path):
    source = tmp_path / "nested.csv"
    source.write_text(
        "value\n" + "".join(f"{index}\n" for index in range(100)),
        encoding="utf-8",
    )
    small = tmp_path / "small.csv"
    large = tmp_path / "large.csv"

    small_count, large_count = _sample_csv_pair(str(source), ",", str(small), str(large), 100, 0.1)

    small_rows = set(small.read_text(encoding="utf-8").splitlines()[1:])
    large_rows = set(large.read_text(encoding="utf-8").splitlines()[1:])
    assert (small_count, large_count) == (10, 20)
    assert small_rows <= large_rows


def test_preflight_calibration_regression_for_skewed_join_and_groupby(tmp_path):
    orders_path = tmp_path / "orders.csv"
    users_path = tmp_path / "users.csv"
    with orders_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["order_id", "user_id", "amount"])
        writer.writerows(
            (
                index,
                0 if index < 160_000 else index % 5_000,
                index % 997,
            )
            for index in range(200_000)
        )
    with users_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["user_id", "segment"])
        writer.writerows((index, f"segment-{index % 10}") for index in range(5_000))

    orders = DataFrame.read_csv(str(orders_path))
    users = DataFrame.read_csv(str(users_path))
    dataframe = orders.join(users, on="user_id").groupby("segment").agg(total=("amount", "sum"))
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        scan_split_bytes=4 << 20,
        chunk_size=2_000,
        broadcast_threshold_bytes=8 << 20,
    )
    actual, _rows = _measure_full_run(dataframe, config)
    reports = [
        dataframe.preflight(sample_fraction=fraction, config=config)
        for fraction in (0.01, 0.02, 0.05, 0.1)
    ]

    assert all(
        report.estimated_peak_range[0] <= actual <= report.estimated_peak_range[1]
        for report in reports
    )
    assert all(0.5 <= report.estimated_peak_bytes / actual <= 2.0 for report in reports)
