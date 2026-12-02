"""Plan analysis, sampled sizing, and Python-callable checks for preflight reports."""

from __future__ import annotations

import ast
import csv
import copy
import hashlib
import heapq
import inspect
import math
import os
import random
import sys
import tempfile
import textwrap
import tracemalloc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from .config import PyFlowConfig
from .executor import Executor, schema_of
from .io import read_header
from .optimizer import optimize
from .plan import (
    Distinct,
    Filter,
    GroupByAggregate,
    Join,
    Limit,
    MapRows,
    PlanNode,
    Project,
    Repartition,
    ScanCSV,
    Sort,
    TopN,
    WithColumn,
)
from .stats import HyperLogLog, gee_ndv
from .tasks import _ENTRY_BASE, _ENTRY_PER_AGG, _ENTRY_PER_KEY

SizingVerdict = Literal["STATIC_ONLY", "TOO_SMALL", "OPTIMAL", "OVER_PROVISIONED", "UNCERTAIN"]
_MODEL_VERSION = "0.3.2"
_DEFAULT_WORKER_BASELINE_BYTES = 30 << 20
# Rounded reciprocal of the median estimate/actual ratio on the original matrix.
_CALIBRATION_FACTOR = 1.04

_BARRIER_NODES = (Join, GroupByAggregate, Sort, Distinct, Repartition, Limit, TopN)
_SHUFFLE_NODES = (Join, GroupByAggregate, Sort, Distinct, Repartition)
_HEAVY_IMPORTS = {"torch", "tensorflow", "pandas", "sklearn", "requests"}
_RISKY_MODULES = {"requests", "urllib", "subprocess", "socket"}


@dataclass
class PreflightReport:
    """Static plan findings and optional sampled sizing estimates."""

    stages: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    udf_issues: list[str] = field(default_factory=list)
    sizing_verdict: str = "STATIC_ONLY"
    estimated_peak_bytes: int | None = None
    estimated_peak_range: tuple[int, int] | None = None
    dominant_component: str | None = None
    component_breakdown: dict[str, int] = field(default_factory=dict)
    model_version: str = _MODEL_VERSION
    worker_baseline_bytes: int | None = None
    estimated_rss_bytes: int | None = None
    completion_confidence: float = 1.0
    total_source_rows: int | None = None
    total_source_bytes: int | None = None
    sample_rows_in: int | None = None
    sample_rows_out: int | None = None
    sample_fanout_ratio: float | None = None
    effective_sample_fraction: float | None = None
    task_budget_bytes: int | None = None
    num_workers: int | None = None
    ai_insights: str | None = None
    recommended_config: PyFlowConfig | None = None
    blocking_issues: list[str] = field(default_factory=list)
    additional_estimates: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        verdicts = {"STATIC_ONLY", "TOO_SMALL", "OPTIMAL", "OVER_PROVISIONED", "UNCERTAIN"}
        if self.sizing_verdict not in verdicts:
            raise ValueError(f"Unsupported sizing verdict: {self.sizing_verdict!r}")
        if self.estimated_peak_bytes is not None and self.estimated_peak_bytes < 0:
            raise ValueError("estimated_peak_bytes must be non-negative or None")
        if self.estimated_peak_range is not None:
            low, high = self.estimated_peak_range
            if low < 0 or high < low:
                raise ValueError("estimated_peak_range must be non-negative and ordered")
            if (
                self.estimated_peak_bytes is not None
                and not low <= self.estimated_peak_bytes <= high
            ):
                raise ValueError("estimated_peak_bytes must fall within estimated_peak_range")
        if self.worker_baseline_bytes is not None and self.worker_baseline_bytes < 0:
            raise ValueError("worker_baseline_bytes must be non-negative or None")
        if self.estimated_rss_bytes is not None and self.estimated_rss_bytes < 0:
            raise ValueError("estimated_rss_bytes must be non-negative or None")
        if not 0.0 <= self.completion_confidence <= 1.0:
            raise ValueError("completion_confidence must be between 0.0 and 1.0")
        for name in (
            "total_source_rows",
            "total_source_bytes",
            "sample_rows_in",
            "sample_rows_out",
            "task_budget_bytes",
            "num_workers",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative or None")
        if any(
            not isinstance(name, str) or not name
            or isinstance(value, bool) or not isinstance(value, int) or value < 0
            for name, value in self.additional_estimates.items()
        ):
            raise ValueError("additional_estimates must map non-empty names to non-negative integers")
        if self.sample_fanout_ratio is not None and (
            not math.isfinite(self.sample_fanout_ratio) or self.sample_fanout_ratio < 0.0
        ):
            raise ValueError("sample_fanout_ratio must be finite and non-negative")
        if (
            self.effective_sample_fraction is not None
            and not 0.0 <= self.effective_sample_fraction <= 1.0
        ):
            raise ValueError("effective_sample_fraction must be between 0.0 and 1.0")

    def summary(self) -> str:
        estimated = (
            _format_bytes(self.estimated_peak_bytes)
            if self.estimated_peak_bytes is not None
            else "not estimated (static analysis)"
        )
        if self.estimated_peak_range is not None:
            low, high = self.estimated_peak_range
            estimated += f" (range {_format_bytes(low)} - {_format_bytes(high)})"
        lines = [
            "PyFlow Preflight Report",
            f"Sizing verdict: {self.sizing_verdict}",
            f"Estimated peak memory: {estimated}",
            (
                f"Estimate range confidence: "
                f"{_range_confidence(*self.estimated_peak_range):.0%} "
                "(1 / (1 + log2(high / low)))"
                if self.estimated_peak_range is not None
                else "Estimate range confidence: unavailable (static analysis only)"
            ),
        ]
        if self.dominant_component:
            lines.append(f"Dominant component: {self.dominant_component}")
        if self.component_breakdown:
            lines.append("Peak-stage components:")
            lines.extend(
                f"  {name}: {_format_bytes(value)}"
                for name, value in sorted(
                    self.component_breakdown.items(), key=lambda item: -item[1]
                )
            )
        if self.estimated_rss_bytes is not None:
            lines.append(f"Estimated peak RSS: {_format_bytes(self.estimated_rss_bytes)}")
        if self.additional_estimates:
            lines.append("Additional workload estimates (heuristic):")
            lines.extend(
                f"  {name}: {_format_bytes(value)}"
                for name, value in sorted(self.additional_estimates.items())
            )
        if self.sample_rows_in is not None and self.sample_rows_out is not None:
            sample = (
                f"Sample rows: {self.sample_rows_in:,} input -> {self.sample_rows_out:,} output"
            )
            if self.sample_fanout_ratio is not None:
                sample += f"; sample output/input ratio: {self.sample_fanout_ratio:.2f}x"
            if self.effective_sample_fraction is not None:
                sample += f"; effective fraction: {self.effective_sample_fraction:.1%}"
            lines.append(sample)
        lines.append(f"Stages ({len(self.stages)}):")
        if not self.stages:
            lines.append("  (none)")
        for stage in self.stages:
            operators = " -> ".join(stage["operators"])
            risks = [
                label
                for key, label in (
                    ("shuffle_risk", "shuffle risk"),
                    ("sort_risk", "sort risk"),
                    ("outer_join_risk", "outer-join risk"),
                )
                if stage[key]
            ]
            suffix = f" [{', '.join(risks)}]" if risks else ""
            deps = stage["depends_on"]
            dep_text = f"; depends on {deps}" if deps else ""
            lines.append(f"  Stage {stage['stage_id']}: {operators}{suffix}{dep_text}")
        lines.append("Blocking issues:")
        if self.blocking_issues:
            lines.extend(f"  - {issue}" for issue in self.blocking_issues)
        else:
            lines.append("  (none)")
        lines.append("Warnings:")
        if self.warnings:
            lines.extend(f"  - {warning}" for warning in self.warnings)
        else:
            lines.append("  (none)")
        lines.append("UDF issues:")
        if self.udf_issues:
            lines.extend(f"  - {issue}" for issue in self.udf_issues)
        else:
            lines.append("  (none)")
        if self.recommended_config is not None:
            config = self.recommended_config
            memory_budget = (
                f"{config.memory_budget_bytes:,}"
                if config.memory_budget_bytes is not None
                else "unset"
            )
            lines.extend(
                (
                    "Recommended config:",
                    f"  n_workers: {config.n_workers}",
                    f"  memory_budget_bytes: {memory_budget}",
                    f"  broadcast_threshold_bytes: {config.broadcast_threshold_bytes:,}",
                    f"  chunk_size: {config.chunk_size:,}",
                    f"  model_version: {self.model_version}",
                )
            )
        if self.ai_insights is not None:
            lines.append("AI Insights:")
            lines.extend(f"  {line}" for line in self.ai_insights.splitlines())
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


class PreflightBlockedError(RuntimeError):
    """Raised when deterministic preflight policy blocks job execution."""

    def __init__(self, report: PreflightReport, blockers: list[str]):
        self.report = report
        self.blockers = list(dict.fromkeys(blockers))
        message = "PyFlow preflight blocked execution:\n" + "\n".join(
            f"- {item}" for item in self.blockers
        )
        super().__init__(message)


def _attribute_path(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attribute_path(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _resolve_call_path(node: ast.AST, imports: dict[str, str]) -> str | None:
    path = _attribute_path(node)
    if path is None:
        return None
    head, separator, tail = path.partition(".")
    base = imports.get(head, head)
    return f"{base}.{tail}" if separator else base


def _is_open_call(node: ast.Call, imports: dict[str, str]) -> bool:
    path = _resolve_call_path(node.func, imports)
    return path in {"open", "builtins.open", "io.open"}


def inspect_udf_callable(fn) -> list[str]:
    """Return static AST findings for a callable, or an empty list if unavailable."""
    if not callable(fn) or inspect.isbuiltin(fn) or getattr(fn, "__name__", None) == "<lambda>":
        return []
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return []
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return []

    label = getattr(fn, "__qualname__", type(fn).__name__)
    import_paths: dict[str, str] = {}
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                bound_name = alias.asname or root
                import_paths[bound_name] = alias.name if alias.asname else root
                if root in _HEAVY_IMPORTS:
                    issues.append(
                        f"{label}: imports heavyweight module {root!r} inside the callable "
                        f"at line {node.lineno}; avoid loading it in worker UDFs."
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            for alias in node.names:
                import_paths[alias.asname or alias.name] = f"{node.module}.{alias.name}"
            if root in _HEAVY_IMPORTS:
                issues.append(
                    f"{label}: imports heavyweight module {root!r} inside the callable "
                    f"at line {node.lineno}; avoid loading it in worker UDFs."
                )

    managed_open_calls = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                managed_open_calls.update(
                    id(child)
                    for child in ast.walk(item.context_expr)
                    if isinstance(child, ast.Call) and _is_open_call(child, import_paths)
                )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        path = _resolve_call_path(node.func, import_paths)
        if path is None:
            continue
        if _is_open_call(node, import_paths) and id(node) not in managed_open_calls:
            issues.append(
                f"{label}: open() is called outside a with context manager at line "
                f"{node.lineno}; use with open(...) to ensure the file is closed."
            )
        module = path.split(".", 1)[0]
        if module in _RISKY_MODULES:
            issues.append(
                f"{label}: calls {path!r} at line {node.lineno}; network or subprocess "
                "operations can hang or make worker retries non-deterministic."
            )
    return list(dict.fromkeys(issues))


def _iter_nodes(root: PlanNode):
    yield root
    for child in root.children:
        yield from _iter_nodes(child)


def _udf_callables(plan: PlanNode):
    seen: set[int] = set()
    for node in _iter_nodes(plan):
        candidates = []
        if isinstance(node, (MapRows, WithColumn)):
            candidates.append(node.fn)
        if isinstance(node, Filter):
            predicate_fn = getattr(node.predicate, "fn", None)
            if callable(predicate_fn):
                candidates.append(predicate_fn)
        for fn in candidates:
            if id(fn) not in seen:
                seen.add(id(fn))
                yield fn


def extract_udf_sources(plan: PlanNode, max_chars: int = 2_000) -> list[str]:
    """Return bounded source snippets for Python callables attached to the plan."""
    snippets = []
    for fn in _udf_callables(plan):
        try:
            source = textwrap.dedent(inspect.getsource(fn)).strip()
        except (OSError, TypeError):
            continue
        if source:
            if len(source) > max_chars:
                source = source[:max_chars].rstrip() + "\n# [source truncated]"
            name = getattr(fn, "__qualname__", type(fn).__name__)
            snippets.append(f"{name}:\n{source}")
    return snippets


def _update_stage_risks(stage: dict, node: PlanNode) -> None:
    stage["shuffle_risk"] |= isinstance(node, _SHUFFLE_NODES)
    stage["sort_risk"] |= isinstance(node, (Sort, TopN))
    stage["outer_join_risk"] |= isinstance(node, Join) and node.how in ("right", "outer")


def _completion_confidence(stages: list[dict], warnings: list[str], udf_issues: list[str]) -> float:
    flag_count = sum(
        int(stage["shuffle_risk"]) + int(stage["sort_risk"]) + int(stage["outer_join_risk"])
        for stage in stages
    )
    score = 1.0 - 0.08 * len(warnings) - 0.06 * len(udf_issues) - 0.02 * flag_count
    return round(max(0.0, min(1.0, score)), 2)


def analyze_plan_static(plan: PlanNode, config: PyFlowConfig | None = None) -> PreflightReport:
    """Analyze the optimized plan without executing tasks or reading CSV data rows.

    CSV schema checks inspect only the header. The optional config contributes worker
    and per-worker budget context for report consumers but does not execute the plan.
    """
    optimized = optimize(plan)
    warnings: list[str] = []
    warning_set: set[str] = set()
    blocking_issues: list[str] = []

    def warn(message: str) -> None:
        if message not in warning_set:
            warning_set.add(message)
            warnings.append(message)

    def block(message: str) -> None:
        if message not in blocking_issues:
            blocking_issues.append(message)
        warn(message)

    schema_cache: dict[int, list[str] | None] = {}

    def schema_of(node: PlanNode) -> list[str] | None:
        node_id = id(node)
        if node_id in schema_cache:
            return schema_cache[node_id]
        schema_cache[node_id] = None
        if isinstance(node, ScanCSV):
            try:
                columns, _ = read_header(node.path, node.delimiter)
            except (OSError, UnicodeError, csv.Error, TypeError) as exc:
                block(f"Could not inspect CSV header for {node.path!r}: {exc}")
                columns = None
            result = columns
        elif isinstance(node, (Filter, Limit, Repartition, Sort, TopN, Distinct)):
            result = schema_of(node.children[0])
        elif isinstance(node, Project):
            result = list(node.columns)
        elif isinstance(node, WithColumn):
            child_schema = schema_of(node.children[0])
            result = None if child_schema is None else list(child_schema)
            if result is not None and node.column_name not in result:
                result.append(node.column_name)
        elif isinstance(node, GroupByAggregate):
            result = list(node.keys) + [output for output, _column, _fn in node.specs]
        elif isinstance(node, Join):
            left_schema = schema_of(node.children[0])
            right_schema = schema_of(node.children[1])
            if left_schema is None or right_schema is None:
                result = None
            else:
                keys = set(node.on)
                right_columns = [
                    column if column not in left_schema else f"{column}_right"
                    for column in right_schema
                    if column not in keys
                ]
                result = list(left_schema) + right_columns
        else:
            result = None
        schema_cache[node_id] = result
        return result

    def warn_missing(references, schema, context: str) -> None:
        if references is None or schema is None:
            return
        missing = sorted(set(references) - set(schema))
        if missing:
            block(f"{context} references missing column(s): {', '.join(missing)}.")

    def check_schema_and_risks(node: PlanNode, filter_above: bool = False) -> None:
        if isinstance(node, Project):
            warn_missing(node.columns, schema_of(node.children[0]), "Project")
        elif isinstance(node, Filter):
            columns_fn = getattr(node.predicate, "columns", None)
            references = columns_fn() if callable(columns_fn) else None
            warn_missing(references, schema_of(node.children[0]), "Filter")
        elif isinstance(node, Join):
            if not node.on:
                extra = "" if filter_above else " No downstream Filter is present."
                warn(
                    "Join has no keys and forms a Cartesian product; add join keys or a "
                    f"selective downstream Filter.{extra}"
                )
            for side, child in zip(("left", "right"), node.children):
                warn_missing(node.on, schema_of(child), f"Join {side} input")
            if node.how in ("right", "outer"):
                warn(
                    f"Join how={node.how!r} retains unmatched rows and may introduce NULLs; "
                    "confirm this outer-join behavior is intentional."
                )
        elif isinstance(node, GroupByAggregate):
            child_schema = schema_of(node.children[0])
            warn_missing(node.keys, child_schema, "GroupByAggregate keys")
            inputs = [column for _output, column, _fn in node.specs if column != "*"]
            warn_missing(inputs, child_schema, "GroupByAggregate")
        elif isinstance(node, Sort):
            child_schema = schema_of(node.children[0])
            warn_missing(node.keys, child_schema, "Sort")
            has_explicit_repartition = any(
                isinstance(child, Repartition) for child in _iter_nodes(node.children[0])
            )
            if node.num_partitions is None and not has_explicit_repartition:
                warn(
                    "Sort has no explicit upstream Repartition or num_partitions; "
                    "consider partitioning the input or using sort(...).limit(n) for Top-N."
                )
        elif isinstance(node, TopN):
            warn_missing(node.keys, schema_of(node.children[0]), "TopN")
        elif isinstance(node, Distinct) and node.subset is not None:
            warn_missing(node.subset, schema_of(node.children[0]), "Distinct")

        child_filter = filter_above or isinstance(node, Filter)
        for child in node.children:
            check_schema_and_risks(child, child_filter)

    schema_of(optimized)
    check_schema_and_risks(optimized)

    if not any(
        isinstance(node, (Limit, TopN, Filter, GroupByAggregate)) for node in _iter_nodes(optimized)
    ):
        warn(
            "Final collection has no Limit, TopN, Filter, or GroupByAggregate; it may "
            "materialize every input row. Add a selective filter or a row limit."
        )

    stages: list[dict] = []

    def add_stage(node: PlanNode, dependencies: list[int], boundary: bool) -> int:
        stage_id = len(stages)
        stage = {
            "stage_id": stage_id,
            "operators": [_node_operator(node)],
            "depends_on": sorted(set(dependencies)),
            "boundary": _node_operator(node) if boundary else None,
            "shuffle_risk": False,
            "sort_risk": False,
            "outer_join_risk": False,
        }
        _update_stage_risks(stage, node)
        stages.append(stage)
        return stage_id

    def build_stages(node: PlanNode) -> tuple[int, bool]:
        child_stages = [build_stages(child) for child in node.children]
        dependencies = [stage_id for stage_id, _is_boundary in child_stages]
        if isinstance(node, _BARRIER_NODES):
            return add_stage(node, dependencies, True), True
        if len(child_stages) == 1 and not child_stages[0][1]:
            stage_id = child_stages[0][0]
            stage = stages[stage_id]
            stage["operators"].append(_node_operator(node))
            _update_stage_risks(stage, node)
            return stage_id, False
        return add_stage(node, dependencies, False), False

    build_stages(optimized)

    udf_issues = [issue for fn in _udf_callables(optimized) for issue in inspect_udf_callable(fn)]
    udf_issues = list(dict.fromkeys(udf_issues))
    workers = config.n_workers if config is not None else None
    task_budget = (
        config.memory_budget_bytes // max(1, config.n_workers)
        if config is not None and config.memory_budget_bytes is not None
        else None
    )

    return PreflightReport(
        stages=stages,
        warnings=warnings,
        udf_issues=udf_issues,
        completion_confidence=_completion_confidence(stages, warnings, udf_issues),
        task_budget_bytes=task_budget,
        num_workers=workers,
        blocking_issues=blocking_issues,
    )


def _node_operator(node: PlanNode) -> str:
    return getattr(node, "name", type(node).__name__)


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if amount < 1024.0 or unit == "TB":
            return f"{amount:,.1f} {unit}" if unit != "B" else f"{value:,} B"
        amount /= 1024.0


def _range_confidence(low: int, high: int) -> float:
    """Map estimate-range width to a confidence score: 1 / (1 + log2(high / low))."""
    if high <= low or low <= 0:
        return 1.0
    return round(1.0 / (1.0 + math.log2(high / low)), 2)


def _csv_data_rows(path: str, delimiter: str) -> int:
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, delimiter=delimiter)
        next(reader, None)
        return sum(1 for row in reader if row)


def _sample_row_count(total_rows: int, fraction: float) -> int:
    return min(total_rows, max(1, int(total_rows * fraction))) if total_rows else 0


def _sample_csv_pair(
    path: str,
    delimiter: str,
    sample_path: str,
    larger_path: str,
    total_rows: int,
    fraction: float,
    include_all: bool = False,
) -> tuple[int, int]:
    """Write nested deterministic samples using bounded-memory priority sampling.

    Small build-side join relations may be kept whole to preserve duplicate keys.
    """
    header, _ = read_header(path, delimiter)
    sample_rows = _sample_row_count(total_rows, fraction)
    larger_rows = _sample_row_count(total_rows, min(1.0, fraction * 2.0))
    if include_all:
        sample_rows = larger_rows = total_rows
    seed = int.from_bytes(
        hashlib.blake2b(os.path.abspath(path).encode("utf-8"), digest_size=8).digest(),
        "big",
    )
    selection_count = sample_rows if larger_rows == total_rows else larger_rows
    priorities: list[tuple[int, int]] = []
    rng = random.Random(seed)
    row_index = 0
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, delimiter=delimiter)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            if selection_count:
                item = (-rng.getrandbits(64), -row_index)
                if len(priorities) < selection_count:
                    heapq.heappush(priorities, item)
                elif item > priorities[0]:
                    heapq.heapreplace(priorities, item)
            row_index += 1

    selected = sorted((-priority, -index) for priority, index in priorities)
    sample_indices = {index for _priority, index in selected[:sample_rows]}
    larger_indices = None if larger_rows == total_rows else {index for _priority, index in selected}
    sample_index = larger_index = row_index = 0
    with (
        open(path, newline="", encoding="utf-8-sig") as source,
        open(sample_path, "w", newline="", encoding="utf-8") as sample_file,
        open(larger_path, "w", newline="", encoding="utf-8") as larger_file,
    ):
        reader = csv.reader(source, delimiter=delimiter)
        sample_writer = csv.writer(sample_file, delimiter=delimiter)
        larger_writer = csv.writer(larger_file, delimiter=delimiter)
        next(reader, None)
        sample_writer.writerow(header)
        larger_writer.writerow(header)
        for row in reader:
            if not row:
                continue
            in_larger = larger_indices is None or row_index in larger_indices
            if in_larger:
                larger_writer.writerow(row)
                larger_index += 1
                if row_index in sample_indices:
                    sample_writer.writerow(row)
                    sample_index += 1
            row_index += 1

    if sample_index != sample_rows or larger_index != larger_rows:
        raise ValueError(
            f"CSV source {path!r} changed while sampling: expected {sample_rows} and "
            f"{larger_rows} rows but sampled {sample_index} and {larger_index}"
        )
    return sample_rows, larger_rows


def _measure_sample(executor: Executor, plan: PlanNode) -> tuple[int, int, int]:
    tracing_started = not tracemalloc.is_tracing()
    if tracing_started:
        tracemalloc.start()
    parts = []
    try:
        baseline, _peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        parts = executor.eval(plan)
        rows_out = sum(part.nrows for part in parts)
        output_bytes = sum(
            chunk.estimated_bytes() for part in parts for chunk in part.iter_chunks()
        )
        _current, peak = tracemalloc.get_traced_memory()
        return max(0, peak - baseline), rows_out, output_bytes
    finally:
        for part in parts:
            part.remove_files()
        if tracing_started:
            tracemalloc.stop()


def _sample_plan_stats(
    executor: Executor, plan: PlanNode, distinct_keys: list[str] | None = None
) -> tuple[int, int, list[tuple]]:
    """Measure sample rows/bytes and optionally collect sampled group keys."""
    parts = []
    try:
        parts = executor.eval(plan)
        row_count = sum(part.nrows for part in parts)
        output_bytes = 0
        values: list[tuple] = []
        for part in parts:
            for chunk in part.iter_chunks():
                output_bytes += chunk.estimated_bytes()
                if distinct_keys is None:
                    continue
                if not distinct_keys:
                    values.extend([()] * chunk.num_rows)
                elif all(key in chunk.columns for key in distinct_keys):
                    values.extend(zip(*(chunk.columns[key] for key in distinct_keys)))
        return row_count, output_bytes, values
    finally:
        for part in parts:
            part.remove_files()


def _execution_stage_nodes(plan: PlanNode) -> tuple[list[list[PlanNode]], dict[int, int]]:
    stages: list[list[PlanNode]] = []
    node_stages: dict[int, int] = {}

    def add(node: PlanNode) -> int:
        stage_id = len(stages)
        stages.append([node])
        node_stages[id(node)] = stage_id
        return stage_id

    def build(node: PlanNode) -> tuple[int, bool]:
        child_stages = [build(child) for child in node.children]
        if isinstance(node, _BARRIER_NODES):
            return add(node), True
        if len(child_stages) == 1 and not child_stages[0][1]:
            stage_id = child_stages[0][0]
            stages[stage_id].append(node)
            node_stages[id(node)] = stage_id
            return stage_id, False
        return add(node), False

    build(plan)
    return stages, node_stages


def _scan_task_count(plan: PlanNode, source_info: dict, config: PyFlowConfig) -> int:
    scans = {}
    for node in _iter_nodes(plan):
        if isinstance(node, ScanCSV):
            key = (os.path.abspath(node.path), node.delimiter, node.multiline)
            scans[key] = node
    tasks = 0
    for key, scan in scans.items():
        if scan.multiline:
            tasks += 1
            continue
        info = source_info.get(key)
        if info is None:
            path = os.path.abspath(scan.path)
            info = next(
                (
                    record
                    for record in source_info.values()
                    if path in record.get("sample_paths", ())
                ),
                None,
            )
        if info is None:
            continue
        size = info["bytes"]
        if config.scan_split_bytes is not None:
            split_bytes = max(1, config.scan_split_bytes)
        else:
            split_bytes = max(4 << 20, min(64 << 20, size // max(1, config.n_workers * 4)))
        tasks += max(1, math.ceil(size / split_bytes))
    return max(1, tasks)


def _plan_sample_fraction(plan: PlanNode, source_info: dict, fallback: float) -> float:
    fractions = []
    for node in _iter_nodes(plan):
        if not isinstance(node, ScanCSV):
            continue
        path = os.path.abspath(node.path)
        for info in source_info.values():
            if path == info.get("sample_path"):
                fractions.append(info["sample_fraction"])
                break
            if path == info.get("larger_path"):
                fractions.append(info["larger_fraction"])
                break
    return min(fractions, default=fallback)


def _worker_pid() -> int:
    return os.getpid()


@lru_cache(maxsize=1)
def _idle_worker_baseline() -> tuple[int, bool]:
    """Return one idle process-worker RSS measurement, or the documented fallback."""
    try:
        import psutil
    except ImportError:
        return _DEFAULT_WORKER_BASELINE_BYTES, False
    try:
        with ProcessPoolExecutor(max_workers=1) as pool:
            pid = pool.submit(_worker_pid).result(timeout=30)
            return psutil.Process(pid).memory_info().rss, True
    except (OSError, RuntimeError, TimeoutError, psutil.Error):
        return _DEFAULT_WORKER_BASELINE_BYTES, False


def _full_plan_ndv(executor: Executor, plan: PlanNode, keys: list[str]) -> int:
    """Compute an HLL cardinality from a full plan pass when explicitly requested."""
    sketch = HyperLogLog()
    parts = []
    try:
        parts = executor.eval(plan)
        for part in parts:
            for chunk in part.iter_chunks():
                if keys:
                    if all(key in chunk.columns for key in keys):
                        for values in zip(*(chunk.columns[key] for key in keys)):
                            sketch.add(values)
                else:
                    for _row in range(chunk.num_rows):
                        sketch.add(())
        return sketch.count()
    finally:
        for part in parts:
            part.remove_files()


def _model_components(
    executor: Executor,
    plan: PlanNode,
    full_plan: PlanNode,
    config: PyFlowConfig,
    source_info: dict,
    source_rows: int,
    sample_fraction: float,
    bytes_per_row: tuple[float, float, float],
    stats: bool = False,
) -> tuple[tuple[int, int, int], dict[str, int], str]:
    """Estimate concurrent per-stage working sets from operator-specific components."""
    workers = max(1, config.n_workers)
    sample_fraction = min(1.0, max(1e-9, sample_fraction))
    stages, node_stages = _execution_stage_nodes(plan)
    stage_components: list[dict[str, list[int]]] = [{} for _ in stages]
    profile_cache: dict[tuple[int, tuple[str, ...] | None], tuple[int, int, list[tuple]]] = {}

    def profile(node: PlanNode, keys: list[str] | None = None):
        cache_key = (id(node), tuple(keys) if keys is not None else None)
        if cache_key not in profile_cache:
            profile_cache[cache_key] = _sample_plan_stats(executor, node, keys)
        return profile_cache[cache_key]

    def add(stage_id: int, name: str, values: tuple[float, float, float]) -> None:
        amounts = stage_components[stage_id].setdefault(name, [0, 0, 0])
        for index, value in enumerate(values):
            amounts[index] += max(0, math.ceil(value))

    low_bpr, point_bpr, high_bpr = bytes_per_row
    sample_groupbys = [node for node in _iter_nodes(plan) if isinstance(node, GroupByAggregate)]
    full_groupbys = [node for node in _iter_nodes(full_plan) if isinstance(node, GroupByAggregate)]
    full_groupby_for_sample = {
        id(sample_node): full_node for sample_node, full_node in zip(sample_groupbys, full_groupbys)
    }
    full_ndv_cache: dict[tuple[int, tuple[str, ...]], int] = {}

    def full_ndv(sample_node: GroupByAggregate) -> int:
        full_node = full_groupby_for_sample[id(sample_node)]
        cache_key = (id(full_node.children[0]), tuple(sample_node.keys))
        if cache_key not in full_ndv_cache:
            full_ndv_cache[cache_key] = _full_plan_ndv(
                executor, full_node.children[0], sample_node.keys
            )
        return full_ndv_cache[cache_key]

    aggregate_joins: set[int] = set()

    def find_aggregate_joins(node: PlanNode, under_aggregate: bool = False) -> None:
        under_aggregate = under_aggregate or isinstance(node, GroupByAggregate)
        if under_aggregate and isinstance(node, Join):
            aggregate_joins.add(id(node))
        for child in node.children:
            find_aggregate_joins(child, under_aggregate)

    find_aggregate_joins(plan)
    task_budget = (
        config.memory_budget_bytes // workers if config.memory_budget_bytes is not None else None
    )
    for stage_id, nodes in enumerate(stages):
        terminal_rows, _terminal_bytes, _terminal_keys = profile(nodes[-1])
        terminal_fraction = _plan_sample_fraction(nodes[-1], source_info, sample_fraction)
        estimated_rows = math.ceil(terminal_rows / terminal_fraction)
        scan_tasks = _scan_task_count(nodes[-1], source_info, config)
        task_count = max(scan_tasks, 1)
        rows_per_partition = max(1, math.ceil(estimated_rows / task_count))
        concurrency = min(workers, task_count)

        if any(
            isinstance(node, (ScanCSV, Filter, Project, MapRows, WithColumn, Limit))
            for node in nodes
        ):
            chunk_rows = min(config.chunk_size, rows_per_partition)
            add(
                stage_id,
                "pipeline working set",
                (
                    chunk_rows * low_bpr * 2 * concurrency,
                    chunk_rows * point_bpr * 2 * concurrency,
                    chunk_rows * high_bpr * 2 * concurrency,
                ),
            )
            for node in nodes:
                if isinstance(node, (MapRows, WithColumn)):
                    columns = (
                        schema_of(
                            node.children[0],
                            lambda scan: read_header(scan.path, scan.delimiter)[0],
                        )
                        or []
                    )
                    row_container_bytes = sys.getsizeof(dict.fromkeys(columns)) + 8
                    add(
                        stage_id,
                        "UDF row materialization",
                        (
                            chunk_rows * row_container_bytes * concurrency * 0.75,
                            chunk_rows * row_container_bytes * concurrency,
                            chunk_rows * row_container_bytes * concurrency * 1.5,
                        ),
                    )

        for node in nodes:
            if isinstance(node, GroupByAggregate):
                child_rows, _child_bytes, key_values = profile(node.children[0], node.keys)
                child_fraction = _plan_sample_fraction(
                    node.children[0], source_info, sample_fraction
                )
                full_child_rows = max(1, math.ceil(child_rows / child_fraction))
                if stats:
                    ndv_for_sizing = full_ndv(node)
                    ndv = (ndv_for_sizing, float(ndv_for_sizing), ndv_for_sizing)
                else:
                    ndv_low, _ndv_point, ndv_for_sizing = gee_ndv(key_values, full_child_rows)
                    ndv = (ndv_low, float(ndv_for_sizing), ndv_for_sizing)
                input_tasks = _scan_task_count(node.children[0], source_info, config)
                map_tasks = min(workers, input_tasks)
                rows_per_map = max(1, math.ceil(full_child_rows / input_tasks))
                reducers = max(
                    1,
                    node.num_partitions
                    or (config.initial_buckets if config.adaptive else config.num_partitions),
                )
                entry_bytes = (
                    _ENTRY_BASE + _ENTRY_PER_KEY * len(node.keys) + _ENTRY_PER_AGG * len(node.specs)
                )
                state_values = []
                shuffle_values = []
                for cardinality in ndv:
                    map_state = min(cardinality, rows_per_map) * entry_bytes * map_tasks
                    reduce_state = (
                        math.ceil(cardinality / reducers) * entry_bytes * min(workers, reducers)
                    )
                    state_values.append(max(map_state, reduce_state))
                    bucket_bytes = math.ceil(full_child_rows / reducers) * point_bpr
                    if task_budget is not None:
                        bucket_bytes = min(task_budget, bucket_bytes)
                    shuffle_values.append(bucket_bytes * min(workers, reducers))
                add(stage_id, "aggregation state", tuple(state_values))
                add(stage_id, "shuffle buffers", tuple(shuffle_values))

            elif isinstance(node, Join):
                left_rows, left_bytes, _ = profile(node.children[0])
                right_rows, right_bytes, _ = profile(node.children[1])
                join_rows, join_bytes, _ = profile(node)
                left_fraction = _plan_sample_fraction(
                    node.children[0], source_info, sample_fraction
                )
                right_fraction = _plan_sample_fraction(
                    node.children[1], source_info, sample_fraction
                )
                left_full = math.ceil(left_rows / left_fraction)
                right_full = math.ceil(right_rows / right_fraction)
                left_bpr = left_bytes / max(1, left_rows)
                right_bpr = right_bytes / max(1, right_rows)
                if node.how == "left":
                    build_rows, build_bpr = right_full, right_bpr
                    build_fraction = right_fraction
                    probe_rows, probe_sample_rows = left_full, left_rows
                    build_sample_bytes = right_bytes
                elif node.how == "inner" and left_bytes < right_bytes:
                    build_rows, build_bpr = left_full, left_bpr
                    build_fraction = left_fraction
                    probe_rows, probe_sample_rows = right_full, right_rows
                    build_sample_bytes = left_bytes
                else:
                    build_rows, build_bpr = right_full, right_bpr
                    build_fraction = right_fraction
                    probe_rows, probe_sample_rows = left_full, left_rows
                    build_sample_bytes = right_bytes
                build_total_bytes = build_rows * build_bpr
                broadcast = (
                    config.adaptive
                    and node.how in ("inner", "left")
                    and config.broadcast_threshold_bytes > 0
                    and build_sample_bytes / build_fraction <= config.broadcast_threshold_bytes
                )
                reducers = max(
                    1,
                    node.num_partitions
                    or (config.initial_buckets if config.adaptive else config.num_partitions),
                )
                if broadcast:
                    build_multiplier = workers
                else:
                    build_multiplier = min(workers, reducers) / reducers
                hash_factor = 2.0
                build_component = build_total_bytes * hash_factor * build_multiplier

                fanout = join_rows / max(1, probe_sample_rows)
                joined_bpr = join_bytes / max(1, join_rows)
                output_fraction = left_fraction * right_fraction
                projected_output_rows = max(
                    join_rows / max(1e-9, output_fraction), probe_rows * fanout
                )
                if node.how == "outer" and right_fraction >= 1.0 and left_fraction < 1.0:
                    left_key_rows = profile(node.children[0], node.on)[2]
                    right_key_rows = profile(node.children[1], node.on)[2]
                    left_keys = Counter(left_key_rows)
                    right_keys = Counter(right_key_rows)
                    left_joinable = {
                        key: count for key, count in left_keys.items() if None not in key
                    }
                    right_joinable = {
                        key: count for key, count in right_keys.items() if None not in key
                    }
                    matching_keys = left_joinable.keys() & right_joinable.keys()
                    matched_sample_rows = sum(
                        left_joinable[key] * right_joinable[key] for key in matching_keys
                    )
                    unmatched_left_sample_rows = sum(
                        count for key, count in left_keys.items() if key not in right_joinable
                    )
                    left_full_rows = math.ceil(left_rows / left_fraction)
                    matched_rows = math.ceil(matched_sample_rows / left_fraction)
                    unmatched_left_rows = math.ceil(unmatched_left_sample_rows / left_fraction)
                    left_nonnull_keys = [key for key in left_key_rows if None not in key]
                    left_nonnull_rows = math.ceil(
                        left_full_rows * len(left_nonnull_keys) / max(1, len(left_key_rows))
                    )
                    left_ndv_high = gee_ndv(left_nonnull_keys, left_nonnull_rows)[2]
                    right_ndv = len(right_joinable)
                    overlap_ratio = len(matching_keys) / max(1, len(left_joinable))
                    matched_right_ndv = min(right_ndv, math.ceil(left_ndv_high * overlap_ratio))
                    unmatched_right_fraction = (
                        max(0, right_ndv - matched_right_ndv) / right_ndv if right_ndv else 0.0
                    )
                    right_null_rows = sum(count for key, count in right_keys.items() if None in key)
                    unmatched_right_rows = (
                        math.ceil(right_full * unmatched_right_fraction) + right_null_rows
                    )
                    projected_output_rows = (
                        matched_rows + unmatched_left_rows + unmatched_right_rows
                    )
                output_per_partition = math.ceil(projected_output_rows / reducers)
                output_chunk_rows = min(
                    output_per_partition,
                    math.ceil(config.chunk_size * max(1.0, fanout)),
                )
                output_component = output_chunk_rows * joined_bpr * min(workers, reducers)
                add(
                    stage_id,
                    "join build hash table",
                    (
                        build_component * 0.75,
                        build_component,
                        build_component * 1.5,
                    ),
                )
                add(
                    stage_id,
                    "join probe output",
                    (
                        output_component * 0.75,
                        output_component,
                        output_component * 1.5,
                    ),
                )
                if id(node) in aggregate_joins:
                    intermediate_bytes = projected_output_rows * joined_bpr
                    add(
                        stage_id,
                        "join-to-aggregate buffers",
                        (
                            intermediate_bytes * 0.2,
                            intermediate_bytes * 0.4,
                            intermediate_bytes * 0.75,
                        ),
                    )
                if not broadcast:
                    shuffle = (
                        min(task_budget, build_total_bytes / reducers)
                        if task_budget is not None
                        else build_total_bytes / reducers
                    )
                    add(
                        stage_id,
                        "shuffle buffers",
                        (
                            shuffle * min(workers, reducers) * 0.75,
                            shuffle * min(workers, reducers),
                            shuffle * min(workers, reducers) * 1.5,
                        ),
                    )

            elif isinstance(node, (Sort, TopN, Distinct, Repartition)):
                input_rows, input_bytes, _ = profile(node.children[0])
                input_fraction = _plan_sample_fraction(
                    node.children[0], source_info, sample_fraction
                )
                full_rows = max(1, math.ceil(input_rows / input_fraction))
                input_bpr = input_bytes / max(1, input_rows)
                reducers = max(
                    1,
                    getattr(node, "num_partitions", None)
                    or (config.initial_buckets if config.adaptive else config.num_partitions),
                )
                rows_per_task = max(1, math.ceil(full_rows / reducers))
                active_tasks = min(workers, reducers)
                if isinstance(node, Sort):
                    amount = rows_per_task * input_bpr * active_tasks
                    component = "sort buffers"
                elif isinstance(node, TopN):
                    amount = min(node.n, rows_per_task) * input_bpr * active_tasks
                    component = "top-n buffers"
                elif isinstance(node, Distinct):
                    amount = rows_per_task * (input_bpr + 64) * active_tasks
                    retained_input = full_rows * input_bpr * 0.05
                    add(
                        stage_id,
                        "distinct input buffers",
                        (
                            retained_input * 0.5,
                            retained_input,
                            retained_input * 3.0,
                        ),
                    )
                    component = "distinct state"
                else:
                    amount = rows_per_task * input_bpr * active_tasks
                    component = "shuffle buffers"
                if task_budget is not None:
                    amount = min(amount, task_budget * active_tasks)
                add(stage_id, component, (amount * 0.75, amount, amount * 1.5))

    root_rows, root_bytes, _root_keys = profile(plan)
    root_fraction = _plan_sample_fraction(plan, source_info, sample_fraction)
    if isinstance(plan, GroupByAggregate):
        child_rows, _child_bytes, key_values = profile(plan.children[0], plan.keys)
        child_fraction = _plan_sample_fraction(plan.children[0], source_info, sample_fraction)
        if stats:
            ndv_for_sizing = full_ndv(plan)
        else:
            _ndv_low, _ndv_point, ndv_for_sizing = gee_ndv(
                key_values, max(1, math.ceil(child_rows / child_fraction))
            )
        collected_rows = max(root_rows, math.ceil(ndv_for_sizing))
    elif isinstance(plan, TopN):
        collected_rows = min(plan.n, math.ceil(root_rows / root_fraction))
    else:
        collected_rows = math.ceil(root_rows / root_fraction)
    root_schema = schema_of(plan, lambda scan: read_header(scan.path, scan.delimiter)[0])
    if root_schema is None:
        root_scan = next(
            (node for node in _iter_nodes(plan) if isinstance(node, ScanCSV)),
            None,
        )
        root_schema = read_header(root_scan.path, root_scan.delimiter)[0] if root_scan else []
    row_dict_bytes = sys.getsizeof(dict.fromkeys(root_schema)) + 8
    result_row_bytes = max(row_dict_bytes, root_bytes / max(1, root_rows))
    collected_bytes = collected_rows * result_row_bytes
    collection_stage = {
        "collected rows": [
            math.ceil(collected_bytes * 0.75),
            math.ceil(collected_bytes),
            math.ceil(collected_bytes * 3.5),
        ]
    }
    stage_components.append(collection_stage)

    stage_totals = [
        tuple(sum(values[index] for values in components.values()) for index in range(3))
        for components in stage_components
    ]
    peak_stage = max(range(len(stage_totals)), key=lambda index: stage_totals[index])
    low_peak, point_peak, high_peak = stage_totals[peak_stage]
    low_peak = math.floor(low_peak * 0.75)
    high_peak = max(high_peak, math.ceil(point_peak * 2.5))
    breakdown = {
        name: math.ceil(values[1] * _CALIBRATION_FACTOR)
        for name, values in stage_components[peak_stage].items()
    }
    dominant = max(breakdown, key=breakdown.get) if breakdown else "pipeline working set"
    low_peak = math.ceil(low_peak * _CALIBRATION_FACTOR)
    point_peak = math.ceil(point_peak * _CALIBRATION_FACTOR)
    high_peak = math.ceil(high_peak * _CALIBRATION_FACTOR)
    return (
        (max(1, low_peak), max(1, point_peak), max(1, high_peak)),
        breakdown,
        dominant,
    )


def _warmup_executor(executor: Executor, sample_dir: str) -> None:
    path = os.path.join(sample_dir, "warmup.csv")
    with open(path, "w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["value"])
        writer.writerows((index,) for index in range(10))
    parts = executor.eval(ScanCSV(path, chunk_size=10))
    for part in parts:
        part.remove_files()


def _build_sample_plan(plan: PlanNode, paths: dict, sample_index: int) -> PlanNode:
    sampled_plan = copy.deepcopy(plan)
    sample_path_field = "sample_path" if sample_index == 1 else "larger_path"
    for node in _iter_nodes(sampled_plan):
        if isinstance(node, ScanCSV):
            key = (os.path.abspath(node.path), node.delimiter, node.multiline)
            node.path = paths[key][sample_path_field]
    return sampled_plan


def run_sample_preflight(
    plan: PlanNode, config: PyFlowConfig, sample_fraction: float = 0.01, stats: bool = False
) -> PreflightReport:
    """Run nested deterministic CSV samples and estimate concurrent stage working sets."""
    if isinstance(sample_fraction, bool) or not isinstance(sample_fraction, (int, float)):
        raise TypeError("sample_fraction must be a number between 0.0 and 1.0")
    if not math.isfinite(sample_fraction) or not 0.0 < sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be greater than 0.0 and at most 1.0")
    if not isinstance(stats, bool):
        raise TypeError("stats must be a bool")

    report = analyze_plan_static(plan, config)
    if report.blocking_issues:
        return report
    optimized = optimize(plan)
    scans = [node for node in _iter_nodes(optimized) if isinstance(node, ScanCSV)]
    if not scans:
        report.warnings.append("Sample sizing requires a CSV scan source; no sample was executed.")
        report.completion_confidence = max(0.0, round(report.completion_confidence - 0.08, 2))
        return report

    source_row_counts: dict[tuple[str, str, bool | None], int] = {}

    def scan_rows(scan: ScanCSV) -> int:
        key = (os.path.abspath(scan.path), scan.delimiter, scan.multiline)
        if key not in source_row_counts:
            source_row_counts[key] = _csv_data_rows(scan.path, scan.delimiter)
        return source_row_counts[key]

    include_all_paths: set[str] = set()
    for node in _iter_nodes(optimized):
        if not isinstance(node, Join):
            continue
        left_scans = [scan for scan in _iter_nodes(node.children[0]) if isinstance(scan, ScanCSV)]
        right_scans = [scan for scan in _iter_nodes(node.children[1]) if isinstance(scan, ScanCSV)]
        left_rows = sum(scan_rows(scan) for scan in left_scans)
        right_rows = sum(scan_rows(scan) for scan in right_scans)
        if node.how == "left":
            build_scans, build_rows = right_scans, right_rows
        elif node.how == "right":
            build_scans, build_rows = left_scans, left_rows
        elif node.how == "outer":
            if left_rows <= right_rows:
                build_scans, build_rows = left_scans, left_rows
            else:
                build_scans, build_rows = right_scans, right_rows
        elif left_rows <= right_rows:
            build_scans, build_rows = left_scans, left_rows
        else:
            build_scans, build_rows = right_scans, right_rows
        probe_rows = left_rows if build_scans is right_scans else right_rows
        if build_rows <= 10_000 and build_rows * 4 < probe_rows:
            include_all_paths.update(os.path.abspath(scan.path) for scan in build_scans)

    with tempfile.TemporaryDirectory(prefix="pyflow-preflight-") as sample_dir:
        source_info: dict[tuple[str, str, bool | None], dict] = {}
        sample_paths = {}
        total_rows = total_bytes = sample_rows_in = larger_rows_in = 0
        for scan in scans:
            key = (os.path.abspath(scan.path), scan.delimiter, scan.multiline)
            if key not in source_info:
                rows = scan_rows(scan)
                source_bytes = os.path.getsize(scan.path)
                index = len(source_info)
                sample_path = os.path.join(sample_dir, f"sample-{index}.csv")
                larger_path = os.path.join(sample_dir, f"sample-large-{index}.csv")
                small_count, large_count = _sample_csv_pair(
                    scan.path,
                    scan.delimiter,
                    sample_path,
                    larger_path,
                    rows,
                    sample_fraction,
                    include_all=os.path.abspath(scan.path) in include_all_paths,
                )
                source_info[key] = {
                    "rows": rows,
                    "bytes": source_bytes,
                    "sample_rows": small_count,
                    "larger_rows": large_count,
                    "sample_fraction": small_count / max(1, rows),
                    "larger_fraction": large_count / max(1, rows),
                    "sample_path": os.path.abspath(sample_path),
                    "larger_path": os.path.abspath(larger_path),
                    "sample_paths": (os.path.abspath(sample_path), os.path.abspath(larger_path)),
                }
                sample_paths[key] = {
                    "sample_path": sample_path,
                    "larger_path": larger_path,
                }
            info = source_info[key]
            total_rows += info["rows"]
            total_bytes += info["bytes"]
            sample_rows_in += info["sample_rows"]
            larger_rows_in += info["larger_rows"]

        sample_plan = _build_sample_plan(optimized, sample_paths, 1)
        larger_plan = _build_sample_plan(optimized, sample_paths, 2)
        # Calibration must not inherit the user's memory budget: Executor
        # changes CSV chunk sizes under a budget, which would make the measured
        # bytes-per-row (and therefore the workload estimate) budget-dependent.
        sample_config = config.copy(
            n_workers=1,
            use_processes=False,
            memory_budget_bytes=None,
            telemetry_path=None,
            shuffle_dir=sample_dir,
            preflight_enabled=False,
        )
        with Executor(config=sample_config) as executor:
            _warmup_executor(executor, sample_dir)
            peak_small, rows_out, _small_output_bytes = _measure_sample(executor, sample_plan)
            peak_large, rows_out_large, _large_output_bytes = _measure_sample(executor, larger_plan)
            sample_fraction_large = min(1.0, larger_rows_in / total_rows) if total_rows else 1.0
            row_delta = larger_rows_in - sample_rows_in
            if larger_rows_in < 500 or row_delta <= 0 or peak_large <= peak_small:
                bytes_per_row = peak_large / max(1, larger_rows_in)
                low_bpr = max(1.0, bytes_per_row / 3.0)
                high_bpr = max(low_bpr, bytes_per_row * 3.0)
                report.warnings.append(
                    "The nested sample was too small or its measured peak did not increase; "
                    "using a conservative per-row fallback with low confidence."
                )
            else:
                bytes_per_row = (peak_large - peak_small) / row_delta
                low_bpr = max(1.0, bytes_per_row * 0.5)
                high_bpr = max(low_bpr, bytes_per_row * 2.0)

            if not any(isinstance(node, (MapRows, WithColumn)) for node in _iter_nodes(optimized)):
                csv_bytes_per_row = max(
                    (info["bytes"] / info["rows"] for info in source_info.values() if info["rows"]),
                    default=0.0,
                )
                bytes_per_row = max(512.0, csv_bytes_per_row)
                low_bpr = bytes_per_row * 0.5
                high_bpr = bytes_per_row * 2.0

            # Estimate unconstrained workload demand independently of the
            # configured budget. The original config is retained below for the
            # sizing verdict; applying its budget here would cap modeled buffers
            # and make the estimate move when only the budget changes.
            estimation_config = config.copy(memory_budget_bytes=None)
            model_range, component_breakdown, dominant = _model_components(
                executor,
                larger_plan,
                optimized,
                estimation_config,
                source_info,
                total_rows,
                sample_fraction_large,
                (low_bpr, bytes_per_row, high_bpr),
                stats=stats,
            )

        workers = max(1, config.n_workers)
        estimated_peak = max(
            model_range[0],
            min(model_range[2], math.ceil(math.sqrt(model_range[0] * model_range[2]))),
        )
        report.total_source_rows = total_rows
        report.total_source_bytes = total_bytes
        report.sample_rows_in = sample_rows_in
        report.sample_rows_out = rows_out
        report.effective_sample_fraction = (
            min(1.0, sample_rows_in / total_rows) if total_rows else 1.0
        )
        report.sample_fanout_ratio = rows_out / max(1, sample_rows_in)
        report.estimated_peak_bytes = estimated_peak
        report.estimated_peak_range = (model_range[0], model_range[2])
        report.completion_confidence = _range_confidence(model_range[0], model_range[2])
        report.dominant_component = dominant
        report.component_breakdown = component_breakdown
        report.model_version = _MODEL_VERSION
        report.num_workers = workers
        report.task_budget_bytes = (
            config.memory_budget_bytes // workers
            if config.memory_budget_bytes is not None
            else None
        )

        if config.use_processes:
            report.worker_baseline_bytes, measured = _idle_worker_baseline()
            report.estimated_rss_bytes = estimated_peak + report.worker_baseline_bytes * workers
            if not measured:
                report.warnings.append(
                    "Worker RSS could not be measured; using the documented 30 MB "
                    "per-worker baseline."
                )

        task_budget = report.task_budget_bytes
        low_per_worker = model_range[0] / workers
        high_per_worker = model_range[2] / workers
        if task_budget is None:
            report.sizing_verdict = "STATIC_ONLY"
            report.warnings.append(
                f"Estimated peak is {_format_bytes(estimated_peak)} "
                f"({_format_bytes(model_range[0])} - {_format_bytes(model_range[2])}); "
                "memory_budget_bytes is unset so sizing cannot be classified."
            )
        elif low_per_worker > 0.85 * task_budget:
            report.sizing_verdict = "TOO_SMALL"
            recommended = math.ceil(model_range[0] / 0.85)
            report.warnings.append(
                f"Even the low estimate exceeds 85% of the per-worker budget; increase "
                f"memory_budget_bytes to at least {_format_bytes(recommended)} or reduce "
                "the workload."
            )
        elif high_per_worker <= 0.85 * task_budget:
            if high_per_worker < 0.10 * task_budget and workers > 2:
                report.sizing_verdict = "OVER_PROVISIONED"
                report.warnings.append(
                    "The high estimate is below 10% of the per-worker budget; consider "
                    "reducing n_workers."
                )
            else:
                report.sizing_verdict = "OPTIMAL"
                report.warnings.append(
                    "The high estimate fits within 85% of the per-worker memory budget."
                )
        else:
            report.sizing_verdict = "UNCERTAIN"
            report.warnings.append(
                f"The estimated range {_format_bytes(model_range[0])} - "
                f"{_format_bytes(model_range[2])} straddles the per-worker budget; "
                "increase the budget or run an explicit stats pass."
            )

        if rows_out_large < rows_out and total_rows:
            report.warnings.append(
                "The larger nested sample returned fewer rows than the smaller sample; "
                "the workload may be data-dependent."
            )
    return report


def _validate_auto_config_inputs(
    available_ram_gb: float, n_workers: int | None, sample_fraction: float
) -> None:
    if (
        isinstance(available_ram_gb, bool)
        or not isinstance(available_ram_gb, (int, float))
        or not math.isfinite(available_ram_gb)
        or available_ram_gb <= 0
    ):
        raise ValueError("available_ram_gb must be a finite positive number")
    if n_workers is not None and (
        isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers < 1
    ):
        raise ValueError("n_workers must be a positive integer or None")
    if (
        isinstance(sample_fraction, bool)
        or not isinstance(sample_fraction, (int, float))
        or not math.isfinite(sample_fraction)
        or not 0.0 < sample_fraction <= 1.0
    ):
        raise ValueError("sample_fraction must be greater than 0.0 and at most 1.0")


def _smallest_join_side_bytes(plan: PlanNode) -> int | None:
    smallest = None
    for node in _iter_nodes(plan):
        if not isinstance(node, Join):
            continue
        for child in node.children:
            source_bytes = sum(
                os.path.getsize(scan.path)
                for scan in _iter_nodes(child)
                if isinstance(scan, ScanCSV) and os.path.exists(scan.path)
            )
            if source_bytes:
                smallest = source_bytes if smallest is None else min(smallest, source_bytes)
    return smallest


def _auto_config_with_report(
    plan: PlanNode,
    available_ram_gb: float = 4.0,
    n_workers: int | None = None,
    sample_fraction: float = 0.02,
    config: PyFlowConfig | None = None,
) -> tuple[PyFlowConfig, PreflightReport]:
    _validate_auto_config_inputs(available_ram_gb, n_workers, sample_fraction)
    base_config = config or PyFlowConfig()
    probe_config = base_config.copy(
        n_workers=1,
        use_processes=False,
        memory_budget_bytes=None,
        telemetry_path=None,
        preflight_enabled=False,
    )
    report = run_sample_preflight(plan, probe_config, sample_fraction)
    estimated_high = (
        report.estimated_peak_range[1]
        if report.estimated_peak_range is not None
        else report.estimated_peak_bytes
    )
    projected_peak = max(1, estimated_high or report.total_source_bytes or 1)

    workers = n_workers if n_workers is not None else max(1, os.cpu_count() or 1)
    available_bytes = int(available_ram_gb * (1 << 30))
    budget_cap = max(1, int(available_bytes * 0.75))
    safe_budget = math.ceil(projected_peak * 1.5)
    total_budget = min(safe_budget, budget_cap)
    workers = min(workers, total_budget)

    rows = report.total_source_rows or 1
    chunk_size = max(1, min(base_config.chunk_size, math.ceil(rows / (workers * 4))))
    small_side_bytes = _smallest_join_side_bytes(plan)
    broadcast_threshold = base_config.broadcast_threshold_bytes
    if small_side_bytes is not None:
        broadcast_threshold = min(8 << 20, max(1 << 20, small_side_bytes * 2))

    recommended = base_config.copy(
        n_workers=workers,
        memory_budget_bytes=total_budget,
        broadcast_threshold_bytes=broadcast_threshold,
        chunk_size=chunk_size,
    )
    report.recommended_config = recommended
    report.warnings = [
        warning
        for warning in report.warnings
        if "memory_budget_bytes is unset so sizing cannot be classified." not in warning
    ]
    report.num_workers = workers
    report.task_budget_bytes = total_budget // workers
    projected_per_worker = projected_peak / workers
    if projected_per_worker > 0.85 * report.task_budget_bytes:
        report.sizing_verdict = "TOO_SMALL"
        report.warnings.append(
            "The available RAM cap prevents the recommended memory budget from providing "
            "enough headroom; increase available_ram_gb or reduce the workload."
        )
    elif projected_per_worker < 0.10 * report.task_budget_bytes and workers > 2:
        report.sizing_verdict = "OVER_PROVISIONED"
        report.warnings.append(
            "The recommended per-worker budget is much larger than the projected workload; "
            "consider reducing n_workers."
        )
    else:
        report.sizing_verdict = "OPTIMAL"
        report.warnings.append(
            "The recommended memory budget provides approximately 1.5x headroom over "
            "projected peak memory."
        )
    return recommended, report


def auto_config(
    plan: PlanNode,
    available_ram_gb: float = 4.0,
    n_workers: int | None = None,
    sample_fraction: float = 0.02,
    config: PyFlowConfig | None = None,
) -> PyFlowConfig:
    """Recommend a configuration from a bounded sample of the optimized plan."""
    recommended, _report = _auto_config_with_report(
        plan,
        available_ram_gb=available_ram_gb,
        n_workers=n_workers,
        sample_fraction=sample_fraction,
        config=config,
    )
    return recommended
