"""Guarded CSV validation and PyFlow execution helpers for the live workbench.

This module deliberately uses the standard-library CSV parser for validation and
PyFlow for all query execution. It is not a production ingestion service.
"""

from __future__ import annotations

import csv
import io
import tempfile
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 32
MAX_CELL_CHARS = 100_000


def validate_csv_bytes(data: bytes) -> dict[str, Any]:
    """Validate a bounded CSV upload and return schema/data-quality observations."""
    if not data:
        raise ValueError("The uploaded CSV is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Upload is {len(data):,} bytes; demo limit is {MAX_UPLOAD_BYTES:,} bytes (5 MiB)."
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded. Convert the file to UTF-8 and retry.") from exc

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError("The CSV has no header row.") from None
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV header: {exc}") from exc

    if not header or all(not name.strip() for name in header):
        raise ValueError("The CSV header is empty.")
    header = [name.strip() for name in header]
    if any(not name for name in header):
        raise ValueError("Every column must have a non-empty header.")
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise ValueError("Duplicate column names are not supported: " + ", ".join(duplicates))
    if len(header) > MAX_COLUMNS:
        raise ValueError(
            f"The demo supports at most {MAX_COLUMNS} columns; uploaded file has {len(header)}."
        )

    missing = Counter()
    type_seen = {name: {"int": True, "float": True, "str": False} for name in header}
    null_rows = 0
    duplicate_rows = 0
    seen_rows: set[tuple[str, ...]] = set()
    row_count = 0
    preview: list[dict[str, str | None]] = []
    warnings: list[str] = []
    try:
        for row in reader:
            if not row:
                continue
            row_count += 1
            if row_count > MAX_ROWS:
                raise ValueError(
                    f"The demo supports at most {MAX_ROWS:,} data rows. This upload exceeds the safe limit."
                )
            if len(row) != len(header):
                raise ValueError(
                    f"Malformed row {reader.line_num}: expected {len(header)} fields, found {len(row)}."
                )
            if any(len(value) > MAX_CELL_CHARS for value in row):
                raise ValueError(
                    f"A field on row {reader.line_num} exceeds the {MAX_CELL_CHARS:,}-character safety limit."
                )
            normalized = tuple(value.strip() for value in row)
            if normalized in seen_rows:
                duplicate_rows += 1
            else:
                seen_rows.add(normalized)
            record = {}
            has_null = False
            for name, value in zip(header, normalized):
                if value == "":
                    missing[name] += 1
                    has_null = True
                    record[name] = None
                    continue
                record[name] = value
                flags = type_seen[name]
                if flags["int"]:
                    try:
                        int(value)
                    except ValueError:
                        flags["int"] = False
                if flags["float"]:
                    try:
                        float(value)
                    except ValueError:
                        flags["float"] = False
                if not flags["int"] and not flags["float"]:
                    flags["str"] = True
            null_rows += int(has_null)
            if len(preview) < 8:
                preview.append(record)
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV near line {reader.line_num}: {exc}") from exc

    if row_count == 0:
        warnings.append("The file contains a header but no data rows.")
    if duplicate_rows:
        warnings.append(
            f"{duplicate_rows:,} duplicate row(s) detected; duplicates are reported, not silently removed."
        )
    if sum(missing.values()):
        warnings.append(
            "Missing values were found. PyFlow's CSV reader represents empty cells as null values."
        )

    schema = []
    for name in header:
        flags = type_seen[name]
        inferred = "int" if flags["int"] else "float" if flags["float"] else "string"
        schema.append(
            {
                "column": name,
                "inferred_type": inferred,
                "missing": missing[name],
                "missing_pct": (100 * missing[name] / row_count) if row_count else 0.0,
            }
        )
    return {
        "columns": header,
        "schema": schema,
        "row_count": row_count,
        "column_count": len(header),
        "duplicate_rows": duplicate_rows,
        "rows_with_missing": null_rows,
        "missing_cells": sum(missing.values()),
        "preview": preview,
        "warnings": warnings,
        "bytes": len(data),
    }


def execute_csv_pipeline(
    data: bytes, *, group_column: str, value_column: str, workers: int = 1, chunk_size: int = 2048
) -> dict[str, Any]:
    """Execute a validated CSV aggregation using PyFlow and return execution evidence."""
    from pyflow import DataFrame, Executor, PyFlowConfig

    report = validate_csv_bytes(data)
    schema = {item["column"]: item["inferred_type"] for item in report["schema"]}
    if group_column not in schema or value_column not in schema:
        raise ValueError("Selected columns are not present in the validated schema.")
    if schema[value_column] not in {"int", "float"}:
        raise ValueError("The aggregation column must contain numeric values.")
    if group_column == value_column:
        raise ValueError("Choose different grouping and numeric aggregation columns.")

    with tempfile.TemporaryDirectory(prefix="pyflow_upload_") as tmp:
        path = Path(tmp) / "uploaded.csv"
        path.write_bytes(data)
        config = PyFlowConfig(
            n_workers=max(1, min(int(workers), 4)),
            use_processes=False,
            chunk_size=max(256, min(int(chunk_size), 8192)),
            memory_budget_bytes=128 << 20,
            adaptive=True,
            preflight_enabled=True,
            preflight_sample_fraction=0.05,
            preflight_block_on_uncertain=True,
            preflight_require_sizing=True,
        )
        frame = DataFrame.read_csv(str(path), chunk_size=config.chunk_size, config=config)
        query = (
            frame.groupby(group_column)
            .agg(row_count=("*", "count"), total=(value_column, "sum"))
            .sort("total", ascending=False)
            .limit(20)
        )
        tracemalloc.start()
        started = time.perf_counter()
        try:
            with Executor(config=config) as engine:
                preflight = engine.preflight(query._plan)
                optimized_plan = engine.explain(query._plan)
                rows = query.collect(engine)  # eval() enforces the preflight gate
                stage_stats = list(engine.stats)
            elapsed = time.perf_counter() - started
            _current, python_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    return {
        "validation": report,
        "rows": rows,
        "optimized_plan": optimized_plan,
        "preflight": preflight.summary(),
        "preflight_report": preflight,
        "stage_stats": stage_stats,
        "elapsed_seconds": elapsed,
        "python_peak_bytes": python_peak,
        "input_bytes": len(data),
        "input_rows": report["row_count"],
        "workers": config.n_workers,
        "chunk_size": config.chunk_size,
        "execution_mode": "threads",
        "engine": "PyFlow",
    }
