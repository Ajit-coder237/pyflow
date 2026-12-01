"""Calibrate sampled preflight estimates against full in-process collections."""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import random
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyflow import DataFrame, PyFlowConfig
from pyflow.executor import Executor


def _write_inputs(directory: Path, row_count: int = 50_000) -> tuple[str, str, str]:
    orders_path = directory / "orders.csv"
    users_path = directory / "users.csv"
    skew_path = directory / "skew.csv"

    with orders_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["order_id", "low_key", "high_key", "user_id", "hot_key", "amount"])
        for index in range(row_count):
            writer.writerow(
                [
                    index,
                    index % 8,
                    index,
                    index % 2_000,
                    0 if index < row_count * 0.8 else index % 97,
                    index % 997,
                ]
            )

    with users_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["user_id", "segment"])
        writer.writerows((index, f"s{index % 10}") for index in range(2_000))

    with skew_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["hot_key", "label"])
        writer.writerows([(0, "hot-a"), (0, "hot-b"), (1, "cold")])

    return str(orders_path), str(users_path), str(skew_path)


def _measure_full_run(dataframe: DataFrame, config: PyFlowConfig) -> int:
    with Executor(config=config) as executor:
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            dataframe.collect(executor)
            _current, peak = tracemalloc.get_traced_memory()
            return max(0, peak - baseline)
        finally:
            tracemalloc.stop()


def _process_tree_rss(process) -> int:
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            total += child.memory_info().rss
        except OSError:
            continue
    return total


def _measure_process_run(dataframe: DataFrame, config: PyFlowConfig) -> tuple[int, int]:
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError(
            'Install benchmark dependencies with: pip install -e ".[bench]"'
        ) from exc

    process = psutil.Process()
    baseline_rss = _process_tree_rss(process)
    peak_rss = baseline_rss
    stop = threading.Event()

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop.is_set():
            try:
                peak_rss = max(peak_rss, _process_tree_rss(process))
            except psutil.Error:
                pass
            time.sleep(0.01)

    with Executor(config=config) as executor:
        sampler = threading.Thread(target=sample_rss, daemon=True)
        tracemalloc.start()
        try:
            baseline_heap, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            sampler.start()
            dataframe.collect(executor)
            _current, peak_heap = tracemalloc.get_traced_memory()
        finally:
            stop.set()
            if sampler.is_alive():
                sampler.join()
            tracemalloc.stop()
    return max(0, peak_heap - baseline_heap), max(0, peak_rss - baseline_rss)


def _write_holdout_inputs(directory: Path, row_count: int = 50_000) -> tuple[str, str]:
    wide_path = directory / "wide_strings.csv"
    with wide_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["id", "value", "group", "flag", "s1", "s2", "s3", "extra"])
        for index in range(row_count):
            writer.writerow(
                [
                    index,
                    index % 997,
                    index % 32,
                    index % 2,
                    f"customer-{index % 4_000:04d}",
                    f"region-{index % 100:03d}",
                    f"payload-{index:08d}",
                    index % 19,
                ]
            )

    zipf_path = directory / "zipf.csv"
    key_space = 5_000
    rng = random.Random(740_119)
    weights = [1 / rank**1.1 for rank in range(1, key_space + 1)]
    with zipf_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["id", "key", "value"])
        keys = rng.choices(range(key_space), weights=weights, k=row_count)
        writer.writerows((index, key, index % 997) for index, key in enumerate(keys))
    return str(wide_path), str(zipf_path)


def run_holdout() -> None:
    print(
        f"Hold-out | Platform: {platform.platform()} | Python: {sys.version.split()[0]} | "
        f"logical CPUs: {os.cpu_count() or 1}"
    )
    with tempfile.TemporaryDirectory(prefix="pyflow-preflight-holdout-") as workdir:
        wide_path, zipf_path = _write_holdout_inputs(Path(workdir))
        wide, zipf = DataFrame.read_csv(wide_path), DataFrame.read_csv(zipf_path)
        cases = [
            (
                "wide strings / chunk=256",
                wide.select("id", "s1", "s2", "s3"),
                PyFlowConfig(n_workers=1, use_processes=False, chunk_size=256),
            ),
            (
                "Zipf s=1.1 / chunk=2048",
                zipf.groupby("key").agg(total=("value", "sum")),
                PyFlowConfig(n_workers=1, use_processes=False, chunk_size=2_048),
            ),
            (
                "Zipf s=1.1 / chunk=10000",
                zipf.groupby("key").agg(total=("value", "sum")),
                PyFlowConfig(n_workers=1, use_processes=False, chunk_size=10_000),
            ),
            (
                "Zipf s=1.1 / chunk=16384",
                zipf.groupby("key").agg(total=("value", "sum")),
                PyFlowConfig(n_workers=1, use_processes=False, chunk_size=16_384),
            ),
            (
                "Zipf s=1.1 / process workers=2",
                zipf.groupby("key").agg(total=("value", "sum")),
                PyFlowConfig(n_workers=2, use_processes=True, chunk_size=2_048),
            ),
        ]
        fractions = (0.01, 0.02, 0.05)
        results = []
        false_optimal = []
        print(
            "| hold-out shape | sample | estimate (MB) | range (MB) | actual (MB) | "
            "estimate / actual |"
        )
        print("|---|---:|---:|---:|---:|---:|")
        for name, dataframe, config in cases:
            reports = [
                dataframe.preflight(sample_fraction=fraction, config=config)
                for fraction in fractions
            ]
            report = reports[1]
            if not results:
                print(f"Frozen estimator model: {report.model_version}")
            if config.use_processes:
                actual_heap, actual = _measure_process_run(dataframe, config)
                baseline = report.worker_baseline_bytes or (30 << 20)
                point = report.estimated_rss_bytes or report.estimated_peak_bytes
                low, high = report.estimated_peak_range
                low += baseline * config.n_workers
                high += baseline * config.n_workers
            else:
                actual = actual_heap = _measure_full_run(dataframe, config)
                low, high = report.estimated_peak_range
                point = report.estimated_peak_bytes
            results.append(
                {
                    "name": name,
                    "inside_range": low <= actual <= high,
                    "within_two_x": 0.5 <= point / max(1, actual) <= 2.0,
                    "stable": (
                        max(item.estimated_peak_bytes for item in reports)
                        <= 1.35 * min(item.estimated_peak_bytes for item in reports)
                    ),
                }
            )
            tight_budget = max(1, int(actual_heap * 0.9))
            tight_report = dataframe.preflight(
                sample_fraction=0.02,
                config=config.copy(memory_budget_bytes=tight_budget),
            )
            if tight_report.sizing_verdict == "OPTIMAL" and actual_heap > tight_budget:
                false_optimal.append(name)
            print(
                f"| {name} ({'RSS delta' if config.use_processes else 'heap'}) | 2% | "
                f"{point / (1 << 20):.2f} | "
                f"{low / (1 << 20):.2f}-{high / (1 << 20):.2f} | "
                f"{actual / (1 << 20):.2f} | {point / max(1, actual):.2f}x |"
            )

        range_count = sum(item["inside_range"] for item in results)
        point_count = sum(item["within_two_x"] for item in results)
        stable_count = sum(item["stable"] for item in results)
        required_range = math.ceil(len(results) * 0.85)
        required_point = math.ceil(len(results) * 0.80)
        print(
            f"Hold-out summary: range={range_count}/{len(results)} (need {required_range}), "
            f"within 2x={point_count}/{len(results)} (need {required_point}), "
            f"stable={stable_count}/{len(results)} (need {len(results)}), "
            f"false OPTIMAL={len(false_optimal)}."
        )
        if false_optimal:
            print(f"False OPTIMAL cases: {', '.join(false_optimal)}")
        failures = (
            range_count < required_range
            or point_count < required_point
            or stable_count != len(results)
            or bool(false_optimal)
        )
        if failures:
            raise SystemExit(1)


def run_original_calibration() -> None:
    print(
        f"Platform: {platform.platform()} | Python: {sys.version.split()[0]} | "
        f"logical CPUs: {os.cpu_count() or 1} | mode: 1 thread"
    )
    with tempfile.TemporaryDirectory(prefix="pyflow-preflight-calibration-") as workdir:
        orders_path, users_path, skew_path = _write_inputs(Path(workdir))
        orders, users, skew = (
            DataFrame.read_csv(path) for path in (orders_path, users_path, skew_path)
        )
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
        print("| shape | sample | estimate (MB) | range (MB) | actual (MB) | estimate / actual |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, dataframe in plans.items():
            config = base_config.copy(
                broadcast_threshold_bytes=0 if name == "shuffle_join" else 8 << 20
            )
            actual = _measure_full_run(dataframe, config)
            for fraction in (0.01, 0.02, 0.05):
                report = dataframe.preflight(sample_fraction=fraction, config=config)
                estimate = report.estimated_peak_bytes or 0
                low, high = report.estimated_peak_range
                print(
                    f"| {name} | {fraction:.0%} | {estimate / (1 << 20):.2f} | "
                    f"{low / (1 << 20):.2f}-{high / (1 << 20):.2f} | "
                    f"{actual / (1 << 20):.2f} | {estimate / max(1, actual):.2f}x |"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="evaluate the frozen estimator on independent workload shapes",
    )
    args = parser.parse_args()
    if args.holdout:
        run_holdout()
    else:
        run_original_calibration()
