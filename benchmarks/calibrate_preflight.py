"""Calibrate sampled preflight estimates against full in-process collections."""

from __future__ import annotations

import csv
import os
import platform
import sys
import tempfile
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


def main() -> None:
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
        print("| shape | sample | estimate (MB) | actual (MB) | estimate / actual |")
        print("|---|---:|---:|---:|---:|")
        for name, dataframe in plans.items():
            config = base_config.copy(
                broadcast_threshold_bytes=0 if name == "shuffle_join" else 8 << 20
            )
            actual = _measure_full_run(dataframe, config)
            for fraction in (0.01, 0.02, 0.05):
                report = dataframe.preflight(sample_fraction=fraction, config=config)
                estimate = report.estimated_peak_bytes or 0
                print(
                    f"| {name} | {fraction:.0%} | {estimate / (1 << 20):.2f} | "
                    f"{actual / (1 << 20):.2f} | {estimate / max(1, actual):.2f}x |"
                )


if __name__ == "__main__":
    main()
