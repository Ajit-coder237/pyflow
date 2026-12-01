"""User-facing lazy DataFrame API."""

from __future__ import annotations
import atexit
import math
import pickle
import threading

from .aggregations import normalize_specs
from .config import PyFlowConfig
from .executor import Executor
from .plan import (
    ScanCSV,
    Filter,
    Project,
    MapRows,
    WithColumn,
    Limit,
    GroupByAggregate,
    Join,
    Repartition,
    Sort,
    Distinct,
)
from .predicate import Column, _coerce
from .preflight import (
    PreflightReport,
    _auto_config_with_report,
    analyze_plan_static,
    extract_udf_sources,
    run_sample_preflight,
)
from .stats import HyperLogLog
from . import config as _config_module

# ----------------------------- default engine --------------------------
_session_lock = threading.Lock()
_session: Executor | None = None


def _default_engine() -> Executor:
    """One shared Executor (and worker pool) reused across actions; rebuilt if the
    global config changed. Avoids paying process-spawn cost on every action."""
    global _session
    cfg = _config_module.get_config()
    with _session_lock:
        if _session is None or _session.config != cfg:
            if _session is not None:
                _session.close()
            _session = Executor(config=cfg.copy())
        return _session


def stop() -> None:
    """Shut down the shared engine (worker processes, temp files)."""
    global _session
    with _session_lock:
        if _session is not None:
            _session.close()
            _session = None


atexit.register(stop)


def _ensure_picklable(obj, name: str):
    try:
        pickle.dumps(obj)
    except Exception as e:
        raise ValueError(
            f"{name} must be picklable so it can run on worker processes "
            f"(use a module-level function, not a lambda/closure): {e}"
        ) from e


class DataFrame:
    def __init__(self, plan, cfg=None):
        self._plan = plan
        self._config = cfg
        self._last_preflight_report: PreflightReport | None = None

    @property
    def last_preflight_report(self) -> PreflightReport | None:
        """Report produced by the most recent auto_config() call, if any."""
        return self._last_preflight_report

    # ---- constructors ------------------------------------------------
    @classmethod
    def read_csv(
        cls,
        path: str,
        chunk_size: int | None = None,
        delimiter: str = ",",
        multiline: bool | None = None,
        config=None,
    ) -> "DataFrame":
        # chunk_size=None => resolved from the *engine's* config at execution time
        return cls(ScanCSV(path, chunk_size, delimiter, multiline), config)

    def __getitem__(self, name: str) -> Column:
        return Column(name)

    # ---- transformations (lazy) --------------------------------------
    def filter(self, predicate) -> "DataFrame":
        return DataFrame(Filter(self._plan, _coerce(predicate)), self._config)

    def select(self, *columns) -> "DataFrame":
        cols = []
        for c in columns:
            cols.extend(c) if isinstance(c, (list, tuple)) else cols.append(c)
        return DataFrame(Project(self._plan, cols), self._config)

    def map(self, fn) -> "DataFrame":
        _ensure_picklable(fn, "map function")
        return DataFrame(MapRows(self._plan, fn), self._config)

    def with_column(self, name: str, fn) -> "DataFrame":
        _ensure_picklable(fn, "with_column function")
        return DataFrame(WithColumn(self._plan, name, fn), self._config)

    def limit(self, n: int) -> "DataFrame":
        return DataFrame(Limit(self._plan, int(n)), self._config)

    def groupby(self, *keys) -> "GroupByFrame":
        flat = []
        for k in keys:
            flat.extend(k) if isinstance(k, (list, tuple)) else flat.append(k)
        if not flat:
            raise ValueError(
                "groupby() needs at least one key; use df.agg(...) for a global aggregate"
            )
        return GroupByFrame(self, flat)

    def agg(self, spec=None, **named) -> "DataFrame":
        """Global aggregate (no grouping): df.agg(total=('salary', 'sum'))."""
        specs = normalize_specs(spec, named)
        return DataFrame(GroupByAggregate(self._plan, [], specs, 1), self._config)

    def join(
        self, other: "DataFrame", on, how: str = "inner", num_partitions: int | None = None
    ) -> "DataFrame":
        """Hash join (adaptive broadcast or shuffled Grace hash join).
        NULL keys never match (SQL semantics). 'inner', 'left', 'right', 'outer'."""
        return DataFrame(Join(self._plan, other._plan, on, how, num_partitions), self._config)

    def repartition(self, n: int) -> "DataFrame":
        return DataFrame(Repartition(self._plan, int(n)), self._config)

    def sort(
        self, *keys, ascending: bool | list[bool] = True, num_partitions: int | None = None
    ) -> "DataFrame":
        """Budgeted external merge sort (fuses with limit(n) into bounded-heap Top-N)."""
        flat = []
        for k in keys:
            flat.extend(k) if isinstance(k, (list, tuple)) else flat.append(k)
        if not flat:
            raise ValueError("sort() needs at least one key column")
        return DataFrame(Sort(self._plan, flat, ascending, num_partitions), self._config)

    sort_values = sort

    def distinct(self, *cols, num_partitions: int | None = None) -> "DataFrame":
        """Hash-partitioned deduplication (across all columns or `cols` subset)."""
        flat = []
        for c in cols:
            flat.extend(c) if isinstance(c, (list, tuple)) else flat.append(c)
        return DataFrame(Distinct(self._plan, flat or None, num_partitions), self._config)

    drop_duplicates = distinct

    def preflight(
        self,
        sample_fraction: float = 0.0,
        ai_audit: bool = False,
        config: PyFlowConfig | None = None,
        stats: bool = False,
    ) -> PreflightReport:
        """Inspect the plan statically, optionally running a bounded CSV sample."""
        if isinstance(sample_fraction, bool) or not isinstance(sample_fraction, (int, float)):
            raise TypeError("sample_fraction must be a number between 0.0 and 1.0")
        if sample_fraction < 0.0 or sample_fraction > 1.0 or not math.isfinite(sample_fraction):
            raise ValueError("sample_fraction must be between 0.0 and 1.0")

        cfg = config or self._get_config()
        report = (
            run_sample_preflight(self._plan, cfg, sample_fraction or 0.02, stats=stats)
            if sample_fraction > 0.0 or stats
            else analyze_plan_static(self._plan, cfg)
        )
        if ai_audit:
            from .ai_auditor import run_ai_audit

            report.ai_insights = run_ai_audit(
                report,
                model_id=cfg.ai_model_id,
                udf_sources=extract_udf_sources(self._plan),
            )
        return report

    def auto_config(
        self,
        available_ram_gb: float = 4.0,
        n_workers: int | None = None,
        sample_fraction: float = 0.02,
    ) -> PyFlowConfig:
        """Recommend worker, memory, broadcast, and chunk settings from a sample."""
        recommended, report = _auto_config_with_report(
            self._plan,
            available_ram_gb=available_ram_gb,
            n_workers=n_workers,
            sample_fraction=sample_fraction,
            config=self._get_config(),
        )
        self._last_preflight_report = report
        return recommended

    def stats(self, columns, approx: bool = True) -> dict[str, int]:
        """Count distinct non-null values in selected columns using HLL by default."""
        if isinstance(columns, str):
            columns = [columns]
        else:
            columns = list(columns)
        if not columns or any(not isinstance(column, str) or not column for column in columns):
            raise ValueError("stats() requires one or more non-empty column names")
        if not isinstance(approx, bool):
            raise TypeError("approx must be a bool")

        sketches = {column: HyperLogLog() for column in columns}
        exact_values = {column: set() for column in columns} if not approx else None
        parts = []
        engine = Executor(config=self._get_config().copy())
        try:
            parts = engine.eval(Project(self._plan, columns))
            for part in parts:
                for chunk in part.iter_chunks():
                    for column in columns:
                        for value in chunk.columns[column]:
                            if value is None:
                                continue
                            if approx:
                                sketches[column].add(value)
                            else:
                                exact_values[column].add(value)
        finally:
            for part in parts:
                part.remove_files()
            engine.close()

        if approx:
            return {column: sketch.count() for column, sketch in sketches.items()}
        return {column: len(values) for column, values in exact_values.items()}

    # ---- actions -----------------------------------------------------
    def _get_config(self):
        return self._config or _config_module.get_config()

    def _engine(self, engine):
        return engine or _default_engine()

    def collect(self, engine=None) -> list[dict]:
        eng = self._engine(engine)
        parts = eng.eval(self._plan)
        try:
            return [r for p in parts for ch in p.iter_chunks() for r in ch.to_rows()]
        finally:
            for p in parts:
                p.remove_files()

    def count(self, engine=None) -> int:
        return self._engine(engine).count(self._plan)

    def head(self, n: int = 5, engine=None) -> list[dict]:
        return self.limit(n).collect(engine)

    def show(self, n: int = 10, engine=None) -> None:
        rows = self.head(n, engine)
        if not rows:
            print("(empty result)")
            return
        cols = list(rows[0].keys())
        widths = {c: max(len(str(c)), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
        print(" | ".join(str(c).ljust(widths[c]) for c in cols))
        print("-+-".join("-" * widths[c] for c in cols))
        for r in rows:
            print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))

    def explain(self, engine=None) -> str:
        text = self._engine(engine).explain(self._plan)
        print(text)
        return text

    def to_pandas(self, engine=None):
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError("pandas is required for to_pandas()") from e
        return pd.DataFrame(self.collect(engine))


class GroupByFrame:
    def __init__(self, df: DataFrame, keys: list[str]):
        self.df, self.keys = df, keys

    def agg(self, spec=None, **named) -> DataFrame:
        """agg({'salary': 'mean'}), agg({'salary': ['sum','max']}) or
        agg(avg_pay=('salary', 'mean'), n=('*', 'count'))."""
        specs = normalize_specs(spec, named)
        clash = [o for o, _c, _f in specs if o in self.keys]
        if clash:
            raise ValueError(
                f"Output column(s) {clash} collide with group-by keys; "
                "use named aggregation, e.g. agg(avg=('salary','mean'))"
            )
        return DataFrame(GroupByAggregate(self.df._plan, self.keys, specs, None), self.df._config)

    def count(self) -> DataFrame:
        """Rows per group, in a column named 'count'."""
        return self.agg(count=("*", "count"))
