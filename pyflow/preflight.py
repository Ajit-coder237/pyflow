"""Static plan and Python-callable checks that never submit execution tasks."""
from __future__ import annotations

import ast
import csv
import inspect
import textwrap
from dataclasses import dataclass, field
from typing import Literal

from .config import PyFlowConfig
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
    """Static-only execution advice; no row data is sampled or materialized."""

    stages: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    udf_issues: list[str] = field(default_factory=list)
    sizing_verdict: str = "STATIC_ONLY"
    estimated_peak_bytes: int | None = None
    completion_confidence: float = 1.0

    def __post_init__(self):
        verdicts = {"STATIC_ONLY", "TOO_SMALL", "OPTIMAL", "OVER_PROVISIONED"}
        if self.sizing_verdict not in verdicts:
            raise ValueError(f"Unsupported sizing verdict: {self.sizing_verdict!r}")
        if self.estimated_peak_bytes is not None and self.estimated_peak_bytes < 0:
            raise ValueError("estimated_peak_bytes must be non-negative or None")
        if not 0.0 <= self.completion_confidence <= 1.0:
            raise ValueError("completion_confidence must be between 0.0 and 1.0")

    def summary(self) -> str:
        estimated = (
            f"{self.estimated_peak_bytes:,} bytes"
            if self.estimated_peak_bytes is not None else "not estimated (static analysis)"
        )
        lines = [
            "PyFlow Preflight Report",
            f"Sizing verdict: {self.sizing_verdict}",
            f"Estimated peak memory: {estimated}",
            f"Completion confidence: {self.completion_confidence:.0%}",
            f"Stages ({len(self.stages)}):",
        ]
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

    CSV schema checks inspect only the header. ``config`` is accepted so callers can
    keep the same preflight interface as future sizing stages; this stage does not
    estimate memory or choose a sizing verdict beyond ``STATIC_ONLY``.
    """
    del config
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

    udf_issues: list[str] = []
    seen_callables: set[int] = set()
    for node in _iter_nodes(optimized):
        candidates = []
        if isinstance(node, (MapRows, WithColumn)):
            candidates.append(node.fn)
        if isinstance(node, Filter):
            predicate_fn = getattr(node.predicate, "fn", None)
            if callable(predicate_fn):
                candidates.append(predicate_fn)
        for fn in candidates:
            if id(fn) not in seen_callables:
                seen_callables.add(id(fn))
                udf_issues.extend(inspect_udf_callable(fn))
    udf_issues = list(dict.fromkeys(udf_issues))

    return PreflightReport(
        stages=stages,
        warnings=warnings,
        udf_issues=udf_issues,
        completion_confidence=_completion_confidence(stages, warnings, udf_issues),
    )


def _node_operator(node: PlanNode) -> str:
    return getattr(node, "name", type(node).__name__)
