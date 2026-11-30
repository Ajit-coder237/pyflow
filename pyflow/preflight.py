"""Plan analysis, sampled sizing, and Python-callable checks for preflight reports."""
from __future__ import annotations

import ast
import csv
import copy
import inspect
import math
import os
import pickle
import sys
import tempfile
import textwrap
import tracemalloc
from dataclasses import dataclass, field
from typing import Literal

from .config import PyFlowConfig
from .executor import Executor
from .io import read_header
from .optimizer import optimize
from .plan import (
    Distinct, Filter, GroupByAggregate, Join, Limit, MapRows, PlanNode, Project,
    Repartition, ScanCSV, Sort, TopN, WithColumn,
)

SizingVerdict = Literal["STATIC_ONLY", "TOO_SMALL", "OPTIMAL", "OVER_PROVISIONED"]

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

    def __post_init__(self):
        verdicts = {"STATIC_ONLY", "TOO_SMALL", "OPTIMAL", "OVER_PROVISIONED"}
        if self.sizing_verdict not in verdicts:
            raise ValueError(f"Unsupported sizing verdict: {self.sizing_verdict!r}")
        if self.estimated_peak_bytes is not None and self.estimated_peak_bytes < 0:
            raise ValueError("estimated_peak_bytes must be non-negative or None")
        if not 0.0 <= self.completion_confidence <= 1.0:
            raise ValueError("completion_confidence must be between 0.0 and 1.0")
        for name in ("total_source_rows", "total_source_bytes", "sample_rows_in",
                     "sample_rows_out", "task_budget_bytes", "num_workers"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative or None")
        if (self.sample_fanout_ratio is not None
                and (not math.isfinite(self.sample_fanout_ratio)
                     or self.sample_fanout_ratio < 0.0)):
            raise ValueError("sample_fanout_ratio must be finite and non-negative")
        if (self.effective_sample_fraction is not None
                and not 0.0 <= self.effective_sample_fraction <= 1.0):
            raise ValueError("effective_sample_fraction must be between 0.0 and 1.0")

    def summary(self) -> str:
        estimated = (_format_bytes(self.estimated_peak_bytes)
                     if self.estimated_peak_bytes is not None
                     else "not estimated (static analysis)")
        lines = [
            "PyFlow Preflight Report",
            f"Sizing verdict: {self.sizing_verdict}",
            f"Estimated peak memory: {estimated}",
            f"Completion confidence: {self.completion_confidence:.0%}",
        ]
        if self.sample_rows_in is not None and self.sample_rows_out is not None:
            sample = (f"Sample rows: {self.sample_rows_in:,} input -> "
                      f"{self.sample_rows_out:,} output")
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
                label for key, label in (
                    ("shuffle_risk", "shuffle risk"),
                    ("sort_risk", "sort risk"),
                    ("outer_join_risk", "outer-join risk"),
                ) if stage[key]
            ]
            suffix = f" [{', '.join(risks)}]" if risks else ""
            deps = stage["depends_on"]
            dep_text = f"; depends on {deps}" if deps else ""
            lines.append(f"  Stage {stage['stage_id']}: {operators}{suffix}{dep_text}")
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
                if config.memory_budget_bytes is not None else "unset"
            )
            lines.extend((
                "Recommended config:",
                f"  n_workers: {config.n_workers}",
                f"  memory_budget_bytes: {memory_budget}",
                f"  broadcast_threshold_bytes: {config.broadcast_threshold_bytes:,}",
                f"  chunk_size: {config.chunk_size:,}",
            ))
        if self.ai_insights is not None:
            lines.append("AI Insights:")
            lines.extend(f"  {line}" for line in self.ai_insights.splitlines())
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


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
                    id(child) for child in ast.walk(item.context_expr)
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


def _completion_confidence(stages: list[dict], warnings: list[str],
                           udf_issues: list[str]) -> float:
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

    def warn(message: str) -> None:
        if message not in warning_set:
            warning_set.add(message)
            warnings.append(message)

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
                warn(f"Could not inspect CSV header for {node.path!r}: {exc}")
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
                    for column in right_schema if column not in keys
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
            warn(f"{context} references missing column(s): {', '.join(missing)}.")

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
        isinstance(node, (Limit, TopN, Filter, GroupByAggregate))
        for node in _iter_nodes(optimized)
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

    udf_issues = [
        issue for fn in _udf_callables(optimized)
        for issue in inspect_udf_callable(fn)
    ]
    udf_issues = list(dict.fromkeys(udf_issues))
    workers = config.n_workers if config is not None else None
    task_budget = (
        config.memory_budget_bytes // max(1, config.n_workers)
        if config is not None and config.memory_budget_bytes is not None else None
    )

    return PreflightReport(
        stages=stages,
        warnings=warnings,
        udf_issues=udf_issues,
        completion_confidence=_completion_confidence(stages, warnings, udf_issues),
        task_budget_bytes=task_budget,
        num_workers=workers,
    )


def _node_operator(node: PlanNode) -> str:
    return getattr(node, "name", type(node).__name__)


def _format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if amount < 1024.0 or unit == "TB":
            return f"{amount:,.1f} {unit}" if unit != "B" else f"{value:,} B"
        amount /= 1024.0


def _csv_data_rows(path: str, delimiter: str) -> int:
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, delimiter=delimiter)
        next(reader, None)
        return sum(1 for row in reader if row)


def _deep_size(value, seen: set[int] | None = None) -> int:
    seen = set() if seen is None else seen
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_deep_size(key, seen) + _deep_size(item, seen)
                    for key, item in value.items())
    elif isinstance(value, (list, tuple, set, frozenset)):
        size += sum(_deep_size(item, seen) for item in value)
    return size


def _sample_csv(path: str, delimiter: str, sample_path: str,
                total_rows: int, fraction: float) -> tuple[int, int, int]:
    header, _ = read_header(path, delimiter)
    sample_rows = min(total_rows, max(1, int(total_rows * fraction))) if total_rows else 0
    deep_bytes = pickle_bytes = 0
    with open(path, newline="", encoding="utf-8-sig") as source, \
            open(sample_path, "w", newline="", encoding="utf-8") as target:
        reader = csv.reader(source, delimiter=delimiter)
        writer = csv.writer(target, delimiter=delimiter)
        next(reader, None)
        writer.writerow(header)
        row_index = sample_index = 0
        target_index = (
            (2 * sample_index + 1) * total_rows // (2 * sample_rows)
            if sample_rows else total_rows
        )
        for row in reader:
            if not row:
                continue
            if row_index == target_index:
                writer.writerow(row)
                deep_bytes += _deep_size(row)
                pickle_bytes += len(pickle.dumps(row, protocol=pickle.HIGHEST_PROTOCOL))
                sample_index += 1
                target_index = (
                    (2 * sample_index + 1) * total_rows // (2 * sample_rows)
                    if sample_index < sample_rows else total_rows
                )
            row_index += 1
    if sample_index != sample_rows:
        raise ValueError(
            f"CSV source {path!r} changed while sampling: expected {sample_rows} "
            f"rows but sampled {sample_index}"
        )
    return sample_rows, deep_bytes, pickle_bytes


def _output_footprint(parts) -> tuple[int, int]:
    deep_bytes = pickle_bytes = 0
    seen: set[int] = set()
    for part in parts:
        for chunk in part.iter_chunks():
            deep_bytes += _deep_size(chunk.columns, seen)
            pickle_bytes += len(pickle.dumps(chunk, protocol=pickle.HIGHEST_PROTOCOL))
    return deep_bytes, pickle_bytes


def _sample_plan_stats(executor: Executor, plan: PlanNode,
                       distinct_keys: list[str] | None = None) -> tuple[int, int, int, int]:
    """Measure rows, output footprint, and optional key cardinality on a sampled subplan."""
    parts = []
    try:
        parts = executor.eval(plan)
        row_count = sum(part.nrows for part in parts)
        deep_bytes, pickle_bytes = _output_footprint(parts)
        distinct_count = 0
        if distinct_keys:
            values = set()
            for part in parts:
                for chunk in part.iter_chunks():
                    columns = chunk.columns
                    if all(key in columns for key in distinct_keys):
                        values.update(zip(*(columns[key] for key in distinct_keys)))
            distinct_count = len(values)
        elif row_count:
            distinct_count = 1
        return row_count, deep_bytes, pickle_bytes, distinct_count
    finally:
        for part in parts:
            part.remove_files()


def _operator_memory_estimate(executor: Executor, plan: PlanNode, sample_peak: int,
                              fraction: float, output_pickle_bytes: int) -> int:
    """Extrapolate narrow, aggregation, and join memory with operator-aware profiles."""
    linear_peak = math.ceil(sample_peak / fraction)
    estimated_peak = linear_peak
    groupby_factors = []

    for node in _iter_nodes(plan):
        if isinstance(node, GroupByAggregate):
            child_rows, _deep, _serialized, distinct_count = _sample_plan_stats(
                executor, node.children[0], node.keys
            )
            if child_rows:
                distinct_ratio = min(1.0, distinct_count / child_rows)
                cardinality_weight = min(1.0, distinct_ratio * 1.5)
                groupby_factors.append(1.0 + (1.0 / fraction - 1.0) * cardinality_weight)

    if groupby_factors:
        estimated_peak = math.ceil(sample_peak * min(groupby_factors))

    for node in _iter_nodes(plan):
        if not isinstance(node, Join):
            continue
        side_stats = [
            _sample_plan_stats(executor, child)
            for child in node.children
        ]
        left_rows, _left_deep, left_bytes, _left_distinct = side_stats[0]
        right_rows, _right_deep, right_bytes, _right_distinct = side_stats[1]
        build_sample_bytes = min(left_bytes, right_bytes)
        build_hash_bytes = math.ceil(build_sample_bytes * 2.5 / fraction)

        join_rows, _join_deep, join_bytes, _join_distinct = _sample_plan_stats(
            executor, node
        )
        join_fanout = join_rows / max(1, left_rows + right_rows)
        projected_join_input_rows = (left_rows + right_rows) / fraction
        projected_join_output_bytes = math.ceil(
            (join_bytes / max(1, join_rows))
            * projected_join_input_rows
            * join_fanout
        )
        estimated_peak = max(
            estimated_peak,
            build_hash_bytes + projected_join_output_bytes,
        )

    return max(1, estimated_peak)


def run_sample_preflight(plan: PlanNode, config: PyFlowConfig,
                         sample_fraction: float = 0.01) -> PreflightReport:
    """Run a bounded, deterministic CSV sample through a local executor."""
    if (isinstance(sample_fraction, bool)
            or not isinstance(sample_fraction, (int, float))):
        raise TypeError("sample_fraction must be a number between 0.0 and 1.0")
    if (not math.isfinite(sample_fraction)
            or not 0.0 < sample_fraction <= 1.0):
        raise ValueError("sample_fraction must be greater than 0.0 and at most 1.0")

    report = analyze_plan_static(plan, config)
    optimized = optimize(plan)
    scans = [node for node in _iter_nodes(optimized) if isinstance(node, ScanCSV)]
    if not scans:
        report.warnings.append(
            "Sample sizing requires a CSV scan source; no sample was executed."
        )
        report.completion_confidence = max(
            0.0, round(report.completion_confidence - 0.08, 2)
        )
        return report

    source_info: dict[tuple[str, str, bool | None], tuple[str, int, int, int, int]] = {}
    with tempfile.TemporaryDirectory(prefix="pyflow-preflight-") as sample_dir:
        sampled_paths: dict[tuple[str, str, bool | None], str] = {}
        total_rows = total_bytes = sample_rows_in = 0
        input_deep_bytes = input_pickle_bytes = 0
        for scan in scans:
            key = (os.path.abspath(scan.path), scan.delimiter, scan.multiline)
            if key not in source_info:
                rows = _csv_data_rows(scan.path, scan.delimiter)
                source_bytes = os.path.getsize(scan.path)
                sample_path = os.path.join(sample_dir, f"source-{len(source_info)}.csv")
                sampled_rows, deep_bytes, pickle_bytes = _sample_csv(
                    scan.path, scan.delimiter, sample_path, rows, sample_fraction
                )
                source_info[key] = (
                    sample_path, rows, source_bytes, sampled_rows, deep_bytes
                )
                input_deep_bytes += deep_bytes
                input_pickle_bytes += pickle_bytes
            sample_path, rows, source_bytes, sampled_rows, _deep_bytes = source_info[key]
            sampled_paths[key] = sample_path
            total_rows += rows
            total_bytes += source_bytes
            sample_rows_in += sampled_rows

        sample_plan = copy.deepcopy(optimized)
        for node in _iter_nodes(sample_plan):
            if isinstance(node, ScanCSV):
                key = (os.path.abspath(node.path), node.delimiter, node.multiline)
                node.path = sampled_paths[key]

        sample_config = config.copy(
            n_workers=1,
            use_processes=False,
            telemetry_path=None,
            shuffle_dir=sample_dir,
        )
        parts = []
        tracing_started = not tracemalloc.is_tracing()
        if tracing_started:
            tracemalloc.start()
        traced_peak = 0
        try:
            with Executor(config=sample_config) as executor:
                # Profile wide operators separately so their cardinality and build-side
                # footprint can inform extrapolation without changing the user plan.
                parts = executor.eval(sample_plan)
                rows_out = sum(part.nrows for part in parts)
                output_deep_bytes, output_pickle_bytes = _output_footprint(parts)
                if tracing_started:
                    _current, traced_peak = tracemalloc.get_traced_memory()
                sample_peak_bytes = max(
                    1, traced_peak, input_deep_bytes, input_pickle_bytes,
                    output_deep_bytes, output_pickle_bytes,
                )
                for part in parts:
                    part.remove_files()
                parts = []
                operator_peak = _operator_memory_estimate(
                    executor,
                    sample_plan,
                    sample_peak_bytes,
                    min(1.0, sample_rows_in / total_rows) if total_rows else 1.0,
                    output_pickle_bytes,
                )
        finally:
            for part in parts:
                part.remove_files()
            if tracing_started:
                tracemalloc.stop()

        effective_fraction = (
            min(1.0, sample_rows_in / total_rows) if total_rows else 1.0
        )
        projected_peak = operator_peak
        workers = max(1, config.n_workers)
        projected_per_worker = projected_peak / workers
        task_budget = (
            config.memory_budget_bytes // workers
            if config.memory_budget_bytes is not None else None
        )

        report.total_source_rows = total_rows
        report.total_source_bytes = total_bytes
        report.sample_rows_in = sample_rows_in
        report.sample_rows_out = rows_out
        report.effective_sample_fraction = effective_fraction
        report.sample_fanout_ratio = rows_out / max(1, sample_rows_in)
        report.estimated_peak_bytes = projected_peak
        report.task_budget_bytes = task_budget
        report.num_workers = workers

        if task_budget is None:
            report.sizing_verdict = "STATIC_ONLY"
            report.warnings.append(
                f"Sampled {sample_rows_in:,} of {total_rows:,} source rows and projected "
                f"peak memory at {_format_bytes(projected_peak)}, but memory_budget_bytes "
                "is unset so sizing cannot be classified."
            )
        elif projected_per_worker > 0.85 * task_budget:
            report.sizing_verdict = "TOO_SMALL"
            recommended = math.ceil(projected_per_worker / 0.85 * workers)
            report.warnings.append(
                f"Projected per-worker peak {_format_bytes(math.ceil(projected_per_worker))} "
                f"exceeds 85% of the {_format_bytes(task_budget)} task budget; increase "
                f"memory_budget_bytes to about {_format_bytes(recommended)} or reduce "
                "the sampled workload."
            )
        elif projected_per_worker < 0.10 * task_budget and workers > 2:
            report.sizing_verdict = "OVER_PROVISIONED"
            report.warnings.append(
                f"Projected per-worker peak {_format_bytes(math.ceil(projected_per_worker))} "
                f"is below 10% of the {_format_bytes(task_budget)} task budget; consider "
                "reducing n_workers for this workload."
            )
        else:
            report.sizing_verdict = "OPTIMAL"
            report.warnings.append(
                f"Projected per-worker peak {_format_bytes(math.ceil(projected_per_worker))} "
                "fits the configured task budget; the current sizing is reasonable."
            )

        confidence_delta = {
            "TOO_SMALL": -0.15,
            "OVER_PROVISIONED": -0.05,
            "OPTIMAL": 0.05,
            "STATIC_ONLY": -0.02,
        }[report.sizing_verdict]
        report.completion_confidence = round(
            max(0.0, min(1.0, report.completion_confidence + confidence_delta)), 2
        )
    return report


def _validate_auto_config_inputs(available_ram_gb: float, n_workers: int | None,
                                 sample_fraction: float) -> None:
    if (isinstance(available_ram_gb, bool)
            or not isinstance(available_ram_gb, (int, float))
            or not math.isfinite(available_ram_gb)
            or available_ram_gb <= 0):
        raise ValueError("available_ram_gb must be a finite positive number")
    if n_workers is not None and (
        isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers < 1
    ):
        raise ValueError("n_workers must be a positive integer or None")
    if (isinstance(sample_fraction, bool)
            or not isinstance(sample_fraction, (int, float))
            or not math.isfinite(sample_fraction)
            or not 0.0 < sample_fraction <= 1.0):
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


def _auto_config_with_report(plan: PlanNode, available_ram_gb: float = 4.0,
                             n_workers: int | None = None, sample_fraction: float = 0.02,
                             config: PyFlowConfig | None = None
                             ) -> tuple[PyFlowConfig, PreflightReport]:
    _validate_auto_config_inputs(available_ram_gb, n_workers, sample_fraction)
    base_config = config or PyFlowConfig()
    probe_config = base_config.copy(
        n_workers=1, use_processes=False, memory_budget_bytes=None, telemetry_path=None,
    )
    report = run_sample_preflight(plan, probe_config, sample_fraction)
    projected_peak = max(1, report.estimated_peak_bytes or report.total_source_bytes or 1)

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
        warning for warning in report.warnings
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
        sizing_delta = -0.15
    elif projected_per_worker < 0.10 * report.task_budget_bytes and workers > 2:
        report.sizing_verdict = "OVER_PROVISIONED"
        report.warnings.append(
            "The recommended per-worker budget is much larger than the projected workload; "
            "consider reducing n_workers."
        )
        sizing_delta = -0.05
    else:
        report.sizing_verdict = "OPTIMAL"
        report.warnings.append(
            "The recommended memory budget provides approximately 1.5x headroom over "
            "projected peak memory."
        )
        sizing_delta = 0.05
    report.completion_confidence = round(
        max(0.0, min(
            1.0,
            _completion_confidence(report.stages, report.warnings, report.udf_issues)
            + sizing_delta,
        )),
        2,
    )
    return recommended, report


def auto_config(plan: PlanNode, available_ram_gb: float = 4.0,
                n_workers: int | None = None, sample_fraction: float = 0.02,
                config: PyFlowConfig | None = None) -> PyFlowConfig:
    """Recommend a configuration from a bounded sample of the optimized plan."""
    recommended, _report = _auto_config_with_report(
        plan,
        available_ram_gb=available_ram_gb,
        n_workers=n_workers,
        sample_fraction=sample_fraction,
        config=config,
    )
    return recommended
