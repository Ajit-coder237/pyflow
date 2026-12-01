"""Driver-side DAG executor.

* Narrow nodes (filter/project/map/with_column) are *fused* with their source into a
  single streaming task per partition; the driver never sees intermediate data.
* Wide nodes (groupby / join / repartition) run as  map stage -> shuffle -> reduce
  stage.  Map tasks hash rows/partials into many fine-grained buckets and report
  their sizes; the driver then plans the reduce side from *measured* sizes
  (adaptive partition coalescing and skew-join splitting, after Spark AQE).
* Optional memory budget: map outputs and reducers spill to disk (Grace-style
  partitioning) instead of growing without bound.
"""

from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
import shutil
import statistics
import tempfile
import time
import uuid
import warnings

from .config import PyFlowConfig
from .optimizer import optimize
from .plan import (
    PlanNode,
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
    TopN,
    Distinct,
)
from .scheduler import LocalScheduler, Task
from .tasks import (
    Block,
    Partition,
    broadcast_join_task,
    join_schema,
    range_partition_task,
    reduce_agg_task,
    reduce_concat_task,
    reduce_distinct_task,
    reduce_join_task,
    reduce_sort_task,
    sample_keys_task,
    sort_local_task,
    stage_task,
    timed,
    topn_map_task,
    _rows_to_chunks,
    CollectSink,
)
from . import io as pio

_NARROW = (Filter, Project, MapRows, WithColumn)


# ----------------------------- planning helpers ------------------------
def schema_of(node: PlanNode, header_fn) -> list[str] | None:
    """Output column names of a plan node, or None if not statically known."""
    if isinstance(node, ScanCSV):
        return list(header_fn(node))
    if isinstance(node, (Filter, Limit, Repartition, Sort, TopN, Distinct)):
        return schema_of(node.children[0], header_fn)
    if isinstance(node, Project):
        return list(node.columns)
    if isinstance(node, WithColumn):
        cs = schema_of(node.children[0], header_fn)
        if cs is None:
            return None
        return cs if node.column_name in cs else cs + [node.column_name]
    if isinstance(node, GroupByAggregate):
        return list(node.keys) + [o for o, _c, _f in node.specs]
    if isinstance(node, Join):
        ls, rs = (schema_of(c, header_fn) for c in node.children)
        return None if ls is None or rs is None else join_schema(ls, rs, node.on)[0]
    return None  # MapRows: unknown


def compute_usecols(
    root: PlanNode, root_needs_all: bool = True, header_fn=None
) -> dict[int, set | None]:
    """Column pruning: which columns of each ScanCSV does the plan actually use?

    Returns {id(scan): set(columns) | None}; None means 'all'. Opaque user code
    (map/with_column functions, callable predicates) disables pruning below it.
    With ``header_fn`` (scan -> column names) requirements also flow through joins:
    each side is asked only for the join keys plus the output columns that came
    from it (colliding names keep their ``_right`` suffix, so the left copy of a
    collided column is retained whenever the right copy is needed)."""
    need: dict[int, set | None] = {}

    def merge(scan, req):
        k = id(scan)
        if k in need:
            cur = need[k]
            need[k] = None if (cur is None or req is None) else (cur | req)
        else:
            need[k] = None if req is None else set(req)

    def visit(node, req):
        if isinstance(node, ScanCSV):
            merge(node, req)
        elif isinstance(node, Filter):
            p = node.predicate.columns()
            visit(node.children[0], None if (req is None or p is None) else req | p)
        elif isinstance(node, Project):
            visit(node.children[0], set(node.columns))
        elif isinstance(node, GroupByAggregate):
            cols = set(node.keys) | {c for _o, c, _f in node.specs if c != "*"}
            visit(node.children[0], cols)
        elif isinstance(node, (Limit, Sort, TopN)):
            if req is not None and isinstance(node, (Sort, TopN)):
                req = req | set(node.keys)
            visit(node.children[0], req)
        elif isinstance(node, Distinct):
            if req is not None:
                req = None if node.subset is None else (req | set(node.subset))
            visit(node.children[0], req)
        elif isinstance(node, Join) and header_fn is not None and req is not None:
            ls, rs = (schema_of(c, header_fn) for c in node.children)
            if ls is None or rs is None:
                visit(node.children[0], None)
                visit(node.children[1], None)
                return
            on = set(node.on)
            back = {(c if c not in ls else f"{c}_right"): c for c in rs if c not in on}
            lreq, rreq = set(on), set(on)
            for n in req:
                if n in ls:
                    lreq.add(n)
                if n in back:
                    rreq.add(back[n])
            lreq |= {c for c in rreq if c in ls}  # keep names that collide
            visit(node.children[0], lreq)
            visit(node.children[1], rreq)
        else:  # MapRows, WithColumn, Repartition, unresolved Join: need every input column
            for c in node.children:
                visit(c, None)

    visit(root, None if root_needs_all else set())
    return need


def coalesce_target(total: int, cfg: PyFlowConfig, n_workers: int) -> float:
    """Advisory reduce-partition size: total/n_workers clamped to [min, target]."""
    return max(cfg.min_partition_bytes, min(cfg.target_partition_bytes, total / max(1, n_workers)))


def plan_groups(sizes: list[int], cfg: PyFlowConfig, n_workers: int) -> list[list[int]]:
    """Group *contiguous* shuffle buckets into reduce partitions (AQE coalescing).

    Target size = total/n_workers (to keep every worker busy), clamped to
    [min_partition_bytes, target_partition_bytes]. Tiny shuffles collapse to one
    task; big ones are capped at the advisory size."""
    nb = len(sizes)
    if not cfg.adaptive:
        return [[b] for b in range(nb)]
    target = coalesce_target(sum(sizes), cfg, n_workers)
    groups, cur, cur_sz = [], [], 0
    for b, s in enumerate(sizes):
        if cur and cur_sz + s > target:
            groups.append(cur)
            cur, cur_sz = [], 0
        cur.append(b)
        cur_sz += s
    if cur:
        groups.append(cur)
    return groups


def split_blocks(blocks: list, k: int) -> list[list]:
    """Distribute blocks over k pieces, largest first, to the lightest piece."""
    k = max(1, min(k, len(blocks)))
    pieces: list[list] = [[] for _ in range(k)]
    load = [0] * k
    for blk in sorted(blocks, key=lambda b: -b.nbytes):
        i = load.index(min(load))
        pieces[i].append(blk)
        load[i] += max(1, blk.nbytes)
    return [p for p in pieces if p]


def split_block_chunks(blocks: list, k: int) -> list[list]:
    """Split blocks into k balanced pieces; if only 1 block has multiple chunks,
    split at chunk granularity so intra-block hot keys can still be parallelised."""
    if len(blocks) > 1:
        return split_blocks(blocks, k)
    if len(blocks) == 1 and k > 1:
        chunks = list(blocks[0].iter_items())
        if len(chunks) > 1:
            sub_blocks = [
                Block(items=[ch], nbytes=ch.estimated_bytes(), count=ch.num_rows) for ch in chunks
            ]
            return split_blocks(sub_blocks, k)
    return [blocks] if blocks else []


def is_skewed(size: int, bucket_sizes: list[int], cfg: PyFlowConfig) -> bool:
    """A bucket is skewed if it is much larger than the median non-empty bucket
    (Spark AQE's rule) and big enough to matter in absolute terms."""
    nz = [s for s in bucket_sizes if s > 0]
    if len(nz) < 2:
        return False
    return size > cfg.skew_factor * statistics.median(nz) and size > cfg.skew_min_bytes


# ----------------------------- executor --------------------------------
class Executor:
    def __init__(self, scheduler=None, config: PyFlowConfig | None = None):
        self.config = config or PyFlowConfig()
        self._own_scheduler = scheduler is None
        self.scheduler = scheduler or LocalScheduler(
            n_workers=self.config.n_workers,
            use_processes=self.config.use_processes,
            max_retries=self.config.max_retries,
        )
        base = self.config.shuffle_dir or tempfile.gettempdir()
        os.makedirs(base, exist_ok=True)
        self.shuffle_dir = os.path.join(base, f"pyflow-{uuid.uuid4().hex[:8]}")
        os.makedirs(self.shuffle_dir)
        self.stats: list[dict] = []
        self._join_strategies: list[str] = []
        self._n_workers = int(getattr(self.scheduler, "n_workers", self.config.n_workers))
        self._shared_fs = bool(getattr(self.scheduler, "shared_fs", False))
        if self.config.memory_budget_bytes and not self._shared_fs:
            warnings.warn(
                "memory_budget_bytes needs a shared filesystem; ignored for "
                "this scheduler (spilling disabled)",
                stacklevel=2,
            )
        self._stage = 0
        self._scan_cache: dict = {}
        self._headers: dict = {}
        self.last_preflight_report = None
        self._preflight_plan: PlanNode | None = None
        self._preflight_cache_key = None

    def _preflight_key(self, root: PlanNode):
        sources = []
        pending = [root]
        seen = set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, ScanCSV):
                try:
                    stat = os.stat(node.path)
                    stamp = (stat.st_size, stat.st_mtime_ns)
                except OSError:
                    stamp = None
                sources.append((os.path.abspath(node.path), node.delimiter, stamp))
            pending.extend(node.children)
        return (id(root), tuple(sources), repr(self.config))

    def preflight(self, root: PlanNode):
        """Analyze a job before execution, optionally using a bounded sample."""
        from .preflight import analyze_plan_static, run_sample_preflight

        fraction = self.config.preflight_sample_fraction
        sample_config = self.config.copy(preflight_enabled=False, telemetry_path=None)
        report = analyze_plan_static(root, sample_config)
        if report.blocking_issues or fraction <= 0.0:
            pass
        else:
            report = run_sample_preflight(root, sample_config, fraction)
        self.last_preflight_report = report
        self._preflight_plan = root
        self._preflight_cache_key = self._preflight_key(root)
        return report

    def require_preflight(self, root: PlanNode):
        """Run and enforce the configured preflight policy, returning its report."""
        self._ensure_preflight(root)
        return self.last_preflight_report

    def run_tasks(self, tasks: list[Task]):
        """Dispatch independent stage tasks through this executor's scheduler."""
        return self.scheduler.run(tasks)

    def _ensure_preflight(self, root: PlanNode) -> None:
        if not self.config.preflight_enabled:
            return
        from .preflight import PreflightBlockedError

        cache_key = self._preflight_key(root)
        if (
            self._preflight_plan is root
            and self._preflight_cache_key == cache_key
            and self.last_preflight_report is not None
        ):
            report = self.last_preflight_report
        else:
            report = self.preflight(root)

        blockers = list(report.blocking_issues)
        if report.sizing_verdict == "TOO_SMALL":
            blockers.append(
                "The estimated working set exceeds the configured per-worker memory budget."
            )
        elif report.sizing_verdict == "UNCERTAIN" and self.config.preflight_block_on_uncertain:
            blockers.append(
                "The memory estimate is too uncertain to approve execution under the current policy."
            )
        elif report.sizing_verdict == "STATIC_ONLY" and self.config.preflight_require_sizing:
            blockers.append(
                "Resource sizing could not be completed; configure a memory budget and a supported sample source."
            )
        if blockers:
            raise PreflightBlockedError(report, blockers)

    # ---- environment passed to every task ----------------------------
    def _task_budget(self):
        cfg = self.config
        if cfg.memory_budget_bytes and self._shared_fs:
            return max(1, cfg.memory_budget_bytes // max(1, self._n_workers))
        return None

    def _chunk_size(self, requested=None) -> int:
        """Rows per chunk. Under a budget, chunks shrink too: the CSV reader holds
        chunk_size *raw* rows (every column, as Python strings) before pruning, which
        would otherwise be a floor the budget cannot get below."""
        cs = requested or self.config.chunk_size
        budget = self._task_budget()
        return max(256, min(cs, budget // 2048)) if budget else cs

    def _env(self) -> dict:
        cfg = self.config
        budget = self._task_budget()
        sched_proc = bool(getattr(self.scheduler, "use_processes", False))
        return {
            "dir": self.shuffle_dir,
            "files": self._shared_fs,
            "shuffle_files": self._shared_fs and sched_proc,
            "inline_max": cfg.inline_result_bytes,
            "task_budget": budget,
            "chunk_size": self._chunk_size(),
        }

    # ---- public entry points -----------------------------------------
    def eval(self, root: PlanNode) -> list[Partition]:
        self._ensure_preflight(root)
        stats_start = len(self.stats)
        strategy_start = len(self._join_strategies)
        optimized = root
        try:
            optimized = self._begin(root, root_needs_all=True)
            parts = self._eval(optimized)
        except BaseException:
            if self.config.telemetry_path is not None:
                self._write_telemetry("FAILED", 0, stats_start, strategy_start, optimized)
            raise
        if self.config.telemetry_path is not None:
            try:
                self._write_telemetry(
                    "SUCCESS",
                    sum(part.nrows for part in parts),
                    stats_start,
                    strategy_start,
                    optimized,
                )
            except BaseException:
                self._release(parts)
                raise
        return parts

    def count(self, root: PlanNode) -> int:
        self._ensure_preflight(root)
        stats_start = len(self.stats)
        strategy_start = len(self._join_strategies)
        optimized = root
        try:
            optimized = self._begin(root, root_needs_all=False)
            if isinstance(optimized, (ScanCSV,) + _NARROW):
                base, ops = self._split(optimized)
                srcs, release = self._sources(base)
                result = int(sum(self._run("count", srcs, ops, ("count",))))
                self._release(release)
            else:
                parts = self._eval(optimized)
                try:
                    result = sum(part.nrows for part in parts)
                finally:
                    self._release(parts)
        except BaseException:
            if self.config.telemetry_path is not None:
                self._write_telemetry("FAILED", 0, stats_start, strategy_start, optimized)
            raise
        if self.config.telemetry_path is not None:
            self._write_telemetry("SUCCESS", result, stats_start, strategy_start, optimized)
        return result

    def _write_telemetry(
        self, status: str, rows_out: int, stats_start: int, strategy_start: int, optimized: PlanNode
    ) -> None:
        path = self.config.telemetry_path
        if path is None:
            return
        counts = Counter()
        pending = [optimized]
        while pending:
            node = pending.pop()
            counts[getattr(node, "name", type(node).__name__)] += 1
            pending.extend(node.children)

        run_stats = self.stats[stats_start:]
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "operators": dict(sorted(counts.items())),
            "join_strategies": self._join_strategies[strategy_start:],
            "rows_out": rows_out,
            "spill_bytes": sum(item.get("spill_bytes", 0) for item in run_stats),
            "spill_count": sum(item.get("spill_count", 0) for item in run_stats),
            "task_wall_max": max(
                (item.get("task_wall_max", 0.0) for item in run_stats), default=0.0
            ),
            "task_wall_sum": sum(item.get("task_wall_sum", 0.0) for item in run_stats),
            "num_workers": self._n_workers,
            "task_budget": self._task_budget(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as telemetry:
            telemetry.write(json.dumps(record, separators=(",", ":"), allow_nan=False))
            telemetry.write("\n")

    def _spill_metrics(self, values) -> tuple[int, int]:
        if self.config.telemetry_path is None:
            return 0, 0
        total_bytes = file_count = 0
        pending = [values]
        while pending:
            value = pending.pop()
            if isinstance(value, Partition):
                paths = value.paths or []
                total_bytes += sum(os.path.getsize(path) for path in paths)
                file_count += len(paths)
            elif isinstance(value, Block):
                if value.path:
                    total_bytes += os.path.getsize(value.path)
                    file_count += 1
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
        return total_bytes, file_count

    def _header(self, scan: ScanCSV) -> list[str]:
        key = (scan.path, scan.delimiter)
        if key not in self._headers:
            self._headers[key] = pio.read_header(scan.path, scan.delimiter)[0]
        return self._headers[key]

    def _begin(self, root, root_needs_all) -> PlanNode:
        opt = optimize(root, self._header) if self.config.predicate_pushdown else root
        self._usecols = (
            compute_usecols(opt, root_needs_all, self._header) if self.config.column_pruning else {}
        )
        self._scan_cache = {}
        return opt

    # ---- plan evaluation ---------------------------------------------
    def _eval(self, node) -> list[Partition]:
        if isinstance(node, GroupByAggregate):
            return self._groupby(node)
        if isinstance(node, Join):
            return self._join(node)
        if isinstance(node, Repartition):
            return self._repartition(node)
        if isinstance(node, Limit):
            return self._limit(node)
        if isinstance(node, Distinct):
            return self._distinct(node)
        if isinstance(node, Sort):
            return self._sort(node)
        if isinstance(node, TopN):
            return self._topn(node)
        base, ops = self._split(node)
        srcs, release = self._sources(base)
        parts = self._run("pipeline", srcs, ops, ("collect",))
        self._release(release)
        return parts

    def _split(self, node):
        """Peel fusable narrow ops off the top: returns (base_node, [op specs])."""
        ops = []
        cur = node
        while isinstance(cur, _NARROW):
            if isinstance(cur, Filter):
                ops.append(("filter", cur.predicate))
            elif isinstance(cur, Project):
                ops.append(("project", list(cur.columns)))
            elif isinstance(cur, MapRows):
                ops.append(("map", cur.fn))
            else:
                ops.append(("with_column", cur.column_name, cur.fn))
            cur = cur.children[0]
        ops.reverse()
        return cur, ops

    def _sources(self, base):
        """Source specs for a pipeline, plus partitions to release afterwards."""
        cfg = self.config
        if isinstance(base, ScanCSV):
            usecols = self._usecols.get(id(base), None)
            usecols = sorted(usecols) if usecols is not None else None
            key = (base.path, base.delimiter, cfg.scan_split_bytes, base.multiline)
            if key not in self._scan_cache:
                self._scan_cache[key] = pio.plan_scan(
                    base.path, cfg.scan_split_bytes, self._n_workers, base.delimiter, base.multiline
                )
            header, types, ranges = self._scan_cache[key]
            if ranges is None:  # multi-line quoted fields: sequential driver scan
                chunks = pio.iter_csv_chunks(
                    base.path, self._chunk_size(base.chunk_size), base.delimiter, usecols, types
                )
                parts = [
                    Partition(i, [ch], None, ch.num_rows, ch.estimated_bytes())
                    for i, ch in enumerate(chunks)
                ]
                return [("partition", p) for p in parts], []
            return [
                (
                    "range",
                    base.path,
                    s,
                    e,
                    header,
                    types,
                    base.delimiter,
                    self._chunk_size(base.chunk_size),
                    usecols,
                )
                for s, e in ranges
            ], []
        parts = self._eval(base)
        return [("partition", p) for p in parts], parts

    def _release(self, parts):
        for p in parts:
            p.remove_files()

    # ---- running a batch of tasks ------------------------------------
    def _run(self, kind, srcs, ops, sink, tag_extra="") -> list:
        self._stage += 1
        tag = f"s{self._stage}{kind[:1]}"
        env = self._env()
        tasks = [
            Task(f"{tag}-{i}", timed, (stage_task, src, ops, sink, env, f"{tag}{i}", i))
            for i, src in enumerate(srcs)
        ]
        out, times = self._submit(tasks, f"{kind} stage {self._stage}")
        spill_bytes, spill_count = self._spill_metrics(out)
        self._record(
            kind, self._stage, len(tasks), times, spill_bytes=spill_bytes, spill_count=spill_count
        )
        return out

    def _submit(self, tasks, what):
        t0 = time.perf_counter()
        res = self.scheduler.run(tasks)
        out, times, walls = [], [], []
        failure = None
        for t in tasks:
            r = res[t.id]
            if not r.ok:
                if failure is None:
                    failure = f"{what}: task {t.id} failed after retries:\n{r.error}"
                continue
            (wall, cpu), value = r.value
            times.append(cpu)
            walls.append(wall)
            out.append(value)
        self._last_wall = time.perf_counter() - t0
        self._last_task_walls = walls
        if failure is not None:
            self._record("failed", self._stage, len(tasks), times, operation=what)
            raise RuntimeError(failure)
        return out, times

    def _record(self, kind, stage, n_tasks, times, **extra):
        walls = getattr(self, "_last_task_walls", [])
        rec = {
            "stage": stage,
            "kind": kind,
            "tasks": n_tasks,
            "task_cpu_max": max(times) if times else 0.0,  # critical path (CPU s)
            "task_cpu_sum": sum(times),  # total work (CPU s)
            "task_wall_max": max(walls) if walls else 0.0,
            "task_wall_sum": sum(walls),
            "wall": getattr(self, "_last_wall", 0.0),
            "spill_bytes": extra.pop("spill_bytes", 0),
            "spill_count": extra.pop("spill_count", 0),
        }
        rec.update(extra)
        self.stats.append(rec)
        if self.config.verbose:
            print(f"[pyflow] {rec}")

    # ---- shuffle plumbing --------------------------------------------
    def _nbuckets(self, requested: int | None) -> int:
        """Shuffle bucket count. None => the engine's num_partitions."""
        n = int(requested or self.config.num_partitions)
        return max(n, self.config.initial_buckets) if self.config.adaptive else max(1, n)

    @staticmethod
    def _bucket_sizes(outs, nb):
        sizes = [0] * nb
        for blocks in outs:
            for b, blk in enumerate(blocks):
                if blk is not None:
                    sizes[b] += blk.nbytes
        return sizes

    @staticmethod
    def _gather(outs, group):
        return [blocks[b] for blocks in outs for b in group if blocks[b] is not None]

    @staticmethod
    def _on_disk(outs) -> int:
        return sum(blk.nbytes for blocks in outs for blk in blocks if blk is not None and blk.path)

    @staticmethod
    def _cleanup(outs):
        for blocks in outs:
            for blk in blocks:
                if blk is not None:
                    blk.remove()

    # ---- group-by ----------------------------------------------------
    def _groupby(self, node: GroupByAggregate) -> list[Partition]:
        base, ops = self._split(node.children[0])
        srcs, release = self._sources(base)
        nb = 1 if not node.keys else self._nbuckets(node.num_partitions)
        raw = self._run("map-agg", srcs, ops, ("agg", node.keys, node.specs, nb))
        outs = [blocks for blocks, _cols in raw]
        self._release(release)
        sizes = self._bucket_sizes(outs, nb)
        groups = plan_groups(sizes, self.config, self._n_workers)
        env = self._env()
        tag = f"s{self._stage}r"
        tasks = [
            Task(
                f"{tag}-{i}",
                timed,
                (
                    reduce_agg_task,
                    self._gather(outs, g),
                    node.keys,
                    node.specs,
                    env,
                    f"{tag}{i}",
                    i,
                ),
            )
            for i, g in enumerate(groups)
        ]
        parts, times = self._submit(tasks, "reduce-agg")
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "reduce-agg",
            self._stage,
            len(tasks),
            times,
            buckets=nb,
            shuffle_bytes=sum(sizes),
            disk_shuffle_bytes=self._on_disk(outs),
            bucket_sizes=sizes,
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._cleanup(outs)
        return parts

    # ---- join --------------------------------------------------------
    @staticmethod
    def _scan_file_bytes(node: PlanNode) -> int | None:
        cur = node
        while isinstance(cur, _NARROW):
            cur = cur.children[0]
        if isinstance(cur, ScanCSV):
            try:
                return os.path.getsize(cur.path)
            except OSError:
                return None
        return None

    def _map_side(self, plan_child, keys, nb):
        base, ops = self._split(plan_child)
        srcs, release = self._sources(base)
        raw = self._run("map-join", srcs, ops, ("bucket", keys, nb))
        self._release(release)
        outs = [blocks for blocks, _c in raw]
        cols = next((c for _b, c in raw if c), [])
        return outs, cols

    def _broadcast_join(
        self,
        probe_node: PlanNode,
        build_parts: list[Partition],
        lcols,
        rcols,
        on: list[str],
        how: str,
        swap: bool,
    ) -> list[Partition]:
        """Stream probe_node and join against an in-memory/spilled broadcast build."""
        base, ops = self._split(probe_node)
        srcs, release = self._sources(base)
        env = self._env()
        self._stage += 1
        tag = f"s{self._stage}b"
        tasks = [
            Task(
                f"{tag}-{i}",
                timed,
                (
                    broadcast_join_task,
                    src,
                    ops,
                    build_parts,
                    lcols,
                    rcols,
                    on,
                    how,
                    swap,
                    env,
                    f"{tag}{i}",
                    i,
                ),
            )
            for i, src in enumerate(srcs)
        ]
        parts, times = self._submit(tasks, "broadcast-join")
        self._release(release)
        self._release(build_parts)
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "broadcast-join",
            self._stage,
            len(tasks),
            times,
            strategy="broadcast",
            broadcast_bytes=sum(p.nbytes for p in build_parts),
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        return parts

    def _join(self, node: Join) -> list[Partition]:
        cfg = self.config
        left_node, right_node = node.children[0], node.children[1]
        lcols_est = schema_of(left_node, self._header)
        rcols_est = schema_of(right_node, self._header)

        # Adaptive Broadcast Hash Join (dynamic join strategy selection)
        thresh = cfg.broadcast_threshold_bytes if cfg.adaptive else 0
        if thresh > 0 and node.how in ("inner", "left"):
            r_est = self._scan_file_bytes(right_node)
            l_est = self._scan_file_bytes(left_node)
            # Candidate 1: right side is small (valid for inner and left joins)
            if r_est is None or r_est <= thresh or (l_est is not None and r_est <= l_est):
                if r_est is None or r_est <= thresh:
                    rparts = self._eval(right_node)
                    rbytes = sum(p.nbytes for p in rparts)
                    if rbytes <= thresh:
                        self._join_strategies.append("broadcast")
                        return self._broadcast_join(
                            left_node, rparts, lcols_est, rcols_est, node.on, node.how, swap=False
                        )
                    # Right turned out larger than threshold; fall through to shuffle
                    # using already-evaluated rparts!
                    self._join_strategies.append("shuffle")
                    return self._shuffle_join(left_node, right_node, node, pre_right=rparts)
            # Candidate 2: inner join where left is small and right is large
            if node.how == "inner" and (l_est is not None and l_est <= thresh):
                lparts = self._eval(left_node)
                lbytes = sum(p.nbytes for p in lparts)
                if lbytes <= thresh:
                    self._join_strategies.append("broadcast")
                    return self._broadcast_join(
                        right_node, lparts, lcols_est, rcols_est, node.on, node.how, swap=True
                    )
                self._join_strategies.append("shuffle")
                return self._shuffle_join(left_node, right_node, node, pre_left=lparts)

        self._join_strategies.append("shuffle")
        return self._shuffle_join(left_node, right_node, node)

    def _shuffle_join(
        self,
        left_node: PlanNode,
        right_node: PlanNode,
        node: Join,
        pre_left: list[Partition] | None = None,
        pre_right: list[Partition] | None = None,
    ) -> list[Partition]:
        cfg = self.config
        nb = self._nbuckets(node.num_partitions)

        def _map_from_parts(parts, keys):
            srcs = [("partition", p) for p in parts]
            raw = self._run("map-join", srcs, [], ("bucket", keys, nb))
            self._release(parts)
            return [blocks for blocks, _c in raw], next((c for _b, c in raw if c), [])

        if pre_left is not None:
            louts, lcols = _map_from_parts(pre_left, node.on)
        else:
            louts, lcols = self._map_side(left_node, node.on, nb)

        if pre_right is not None:
            routs, rcols = _map_from_parts(pre_right, node.on)
        else:
            routs, rcols = self._map_side(right_node, node.on, nb)

        for side, cols in (("left", lcols), ("right", rcols)):
            miss = [k for k in node.on if k not in cols]
            if cols and miss:
                raise KeyError(f"Join key(s) {miss} not found in {side} columns {cols}")
        lsz, rsz = self._bucket_sizes(louts, nb), self._bucket_sizes(routs, nb)
        groups = plan_groups([a + b for a, b in zip(lsz, rsz)], cfg, self._n_workers)
        total = sum(lsz) + sum(rsz)
        target = coalesce_target(total, cfg, self._n_workers)
        env = self._env()
        tag = f"s{self._stage}r"
        jobs, n_split = [], 0
        for g in groups:
            lb, rb = self._gather(louts, g), self._gather(routs, g)
            single = len(g) == 1  # coalesced groups are <= target by construction
            gl, gr = sum(lsz[b] for b in g), sum(rsz[b] for b in g)
            can_split_left = node.how in ("inner", "left")
            can_split_right = node.how in ("inner", "right")
            if cfg.adaptive and single and can_split_left and gl > 0 and is_skewed(gl, lsz, cfg):
                pieces = split_block_chunks(lb, max(2, math.ceil(gl / target)))
                if len(pieces) > 1:
                    jobs += [(p, rb) for p in pieces]
                    n_split += 1
                else:
                    jobs.append((lb, rb))
            elif cfg.adaptive and single and can_split_right and gr > 0 and is_skewed(gr, rsz, cfg):
                pieces = split_block_chunks(rb, max(2, math.ceil(gr / target)))
                if len(pieces) > 1:
                    jobs += [(lb, p) for p in pieces]
                    n_split += 1
                else:
                    jobs.append((lb, rb))
            else:
                jobs.append((lb, rb))
        tasks = [
            Task(
                f"{tag}-{i}",
                timed,
                (reduce_join_task, lb, rb, lcols, rcols, node.on, node.how, env, f"{tag}{i}", i),
            )
            for i, (lb, rb) in enumerate(jobs)
        ]
        parts, times = self._submit(tasks, "reduce-join")
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "reduce-join",
            self._stage,
            len(tasks),
            times,
            buckets=nb,
            strategy="shuffle",
            shuffle_bytes=sum(lsz) + sum(rsz),
            skew_splits=n_split,
            disk_shuffle_bytes=self._on_disk(louts) + self._on_disk(routs),
            bucket_sizes=[a + b for a, b in zip(lsz, rsz)],
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._cleanup(louts)
        self._cleanup(routs)
        return parts

    # ---- repartition / limit -----------------------------------------
    def _repartition(self, node: Repartition) -> list[Partition]:
        base, ops = self._split(node.children[0])
        srcs, release = self._sources(base)
        n = max(1, int(node.num_partitions))
        raw = self._run("map-repart", srcs, ops, ("bucket", None, n))
        outs = [blocks for blocks, _c in raw]
        self._release(release)
        env = self._env()
        tag = f"s{self._stage}r"
        tasks = [
            Task(
                f"{tag}-{b}",
                timed,
                (reduce_concat_task, self._gather(outs, [b]), env, f"{tag}{b}", b),
            )
            for b in range(n)
        ]
        parts, times = self._submit(tasks, "reduce-concat")
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "reduce-concat",
            self._stage,
            n,
            times,
            buckets=n,
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._cleanup(outs)
        return parts

    def _limit(self, node: Limit) -> list[Partition]:
        """Global limit: per-partition limit pushed into the pipeline, run in waves so
        a small limit over a big file stops after the first few partitions."""
        n = node.n
        base, ops = self._split(node.children[0])
        ops = ops + [("limit", n)]
        srcs, release = self._sources(base)
        env = self._env()
        got: list[Partition] = []
        total, wave = 0, max(1, self._n_workers)
        self._stage += 1
        tag = f"s{self._stage}l"
        done_tasks, all_times = 0, []
        for w in range(0, len(srcs), wave):
            if total >= n:
                break
            batch = srcs[w : w + wave]
            tasks = [
                Task(
                    f"{tag}-{w + i}",
                    timed,
                    (stage_task, s, ops, ("collect",), env, f"{tag}{w + i}", w + i),
                )
                for i, s in enumerate(batch)
            ]
            parts, times = self._submit(tasks, "limit")
            done_tasks += len(tasks)
            all_times += times
            for p in parts:
                got.append(p)
                total += p.nrows
        spill_bytes, spill_count = self._spill_metrics(got)
        self._record(
            "limit",
            self._stage,
            done_tasks,
            all_times,
            partitions_total=len(srcs),
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._release(release)
        # trim to exactly n rows in source order
        out_chunks, left = [], n
        for p in got:
            for ch in p.iter_chunks():
                if left <= 0:
                    break
                take = min(left, ch.num_rows)
                if take:
                    out_chunks.append(ch if take == ch.num_rows else ch.slice(0, take))
                    left -= take
        for p in got:
            p.remove_files()
        if not out_chunks:
            return [Partition(0, [], None, 0, 0)]
        return [Partition(0, out_chunks, None, sum(c.num_rows for c in out_chunks), 0)]

    # ---- distinct / sort / topn --------------------------------------
    def _distinct(self, node: Distinct) -> list[Partition]:
        base, ops = self._split(node.children[0])
        srcs, release = self._sources(base)
        nb = self._nbuckets(node.num_partitions)
        raw = self._run("map-distinct", srcs, ops, ("distinct", node.subset, nb))
        outs = [blocks for blocks, _c in raw]
        cols = next((c for _b, c in raw if c), [])
        self._release(release)
        sizes = self._bucket_sizes(outs, nb)
        groups = plan_groups(sizes, self.config, self._n_workers)
        env = self._env()
        tag = f"s{self._stage}d"
        tasks = [
            Task(
                f"{tag}-{i}",
                timed,
                (
                    reduce_distinct_task,
                    self._gather(outs, g),
                    cols,
                    node.subset,
                    env,
                    f"{tag}{i}",
                    i,
                ),
            )
            for i, g in enumerate(groups)
        ]
        parts, times = self._submit(tasks, "reduce-distinct")
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "reduce-distinct",
            self._stage,
            len(tasks),
            times,
            buckets=nb,
            shuffle_bytes=sum(sizes),
            disk_shuffle_bytes=self._on_disk(outs),
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._cleanup(outs)
        return parts

    def _topn(self, node: TopN) -> list[Partition]:
        base, ops = self._split(node.children[0])
        srcs, release = self._sources(base)
        env = self._env()
        self._stage += 1
        tag = f"s{self._stage}t"
        tasks = [
            Task(
                f"{tag}-{i}",
                timed,
                (topn_map_task, src, ops, node.keys, node.ascending, node.n, env, f"{tag}{i}", i),
            )
            for i, src in enumerate(srcs)
        ]
        raw, times = self._submit(tasks, "topn")
        self._release(release)
        cols = next((c for c, _r in raw if c), [])
        all_rows = [r for _c, rows in raw for r in rows]
        if cols and all_rows:
            from .tasks import _sort_key_tuple

            kidx = [cols.index(k) for k in node.keys]
            all_rows.sort(key=lambda rt: _sort_key_tuple(rt, kidx, node.ascending))
            all_rows = all_rows[: node.n]
        sink = CollectSink(env, f"{tag}-out")
        _rows_to_chunks(all_rows, cols, env["chunk_size"], sink)
        parts = [sink.finish(0)]
        spill_bytes, spill_count = self._spill_metrics(parts)
        self._record(
            "topn",
            self._stage,
            len(tasks),
            times,
            limit=node.n,
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        return parts

    def _sort(self, node: Sort) -> list[Partition]:
        base, ops = self._split(node.children[0])
        srcs, release = self._sources(base)
        env = self._env()
        if len(srcs) <= 1:
            self._stage += 1
            tag = f"s{self._stage}s"
            tasks = [
                Task(
                    f"{tag}-{i}",
                    timed,
                    (sort_local_task, src, ops, node.keys, node.ascending, env, f"{tag}{i}", i),
                )
                for i, src in enumerate(srcs)
            ]
            parts, times = self._submit(tasks, "sort-local")
            self._release(release)
            spill_bytes, spill_count = self._spill_metrics(parts)
            self._record(
                "sort",
                self._stage,
                len(tasks),
                times,
                partitions=len(parts),
                spill_bytes=spill_bytes,
                spill_count=spill_count,
            )
            return parts

        # Multi-partition parallel range-partitioned external merge sort
        parts = self._run("map-sort-in", srcs, ops, ("collect",))
        self._release(release)
        total_rows = sum(p.nrows for p in parts)
        if total_rows == 0:
            return parts[:1]

        # Sample keys to pick k-1 range splitters
        self._stage += 1
        stag = f"s{self._stage}smp"
        stasks = [
            Task(f"{stag}-{i}", timed, (sample_keys_task, p, node.keys, node.ascending, 64))
            for i, p in enumerate(parts)
        ]
        sraw, stimes = self._submit(stasks, "sort-sample")
        self._record("sort-sample", self._stage, len(stasks), stimes)
        cols = next((c for c, _s in sraw if c), [])
        samples = sorted(sk for _c, s in sraw for sk in s)

        k = max(1, min(int(node.num_partitions or self._n_workers), max(1, len(samples))))
        if k <= 1 or not samples:
            splitters: list = []
        else:
            splitters = [samples[(i * len(samples)) // k] for i in range(1, k)]

        # Range-partition into len(splitters)+1 ordered buckets
        self._stage += 1
        ptag = f"s{self._stage}rp"
        ptasks = [
            Task(
                f"{ptag}-{i}",
                timed,
                (
                    range_partition_task,
                    p,
                    cols,
                    node.keys,
                    node.ascending,
                    splitters,
                    env,
                    f"{ptag}{i}",
                ),
            )
            for i, p in enumerate(parts)
        ]
        outs, ptimes = self._submit(ptasks, "sort-range-part")
        self._release(parts)
        spill_bytes, spill_count = self._spill_metrics(outs)
        self._record(
            "sort-range-part",
            self._stage,
            len(ptasks),
            ptimes,
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )

        nb = len(splitters) + 1
        self._stage += 1
        rtag = f"s{self._stage}sr"
        rtasks = [
            Task(
                f"{rtag}-{b}",
                timed,
                (
                    reduce_sort_task,
                    self._gather(outs, [b]),
                    cols,
                    node.keys,
                    node.ascending,
                    env,
                    f"{rtag}{b}",
                    b,
                ),
            )
            for b in range(nb)
        ]
        sorted_parts, rtimes = self._submit(rtasks, "sort-merge")
        spill_bytes, spill_count = self._spill_metrics(sorted_parts)
        self._record(
            "sort-merge",
            self._stage,
            nb,
            rtimes,
            buckets=nb,
            spill_bytes=spill_bytes,
            spill_count=spill_count,
        )
        self._cleanup(outs)
        return sorted_parts

    # ---- lifecycle ---------------------------------------------------
    def explain(self, root: PlanNode) -> str:
        opt = optimize(root, self._header) if self.config.predicate_pushdown else root
        uc = compute_usecols(opt, True, self._header) if self.config.column_pruning else {}
        lines = ["Logical Plan:", root.tree()]
        if opt.tree() != root.tree():
            lines += ["", "Optimized Plan:", opt.tree()]
        lines += ["", "Optimizer:"]
        scans = []

        def walk(n):
            if isinstance(n, ScanCSV):
                scans.append(n)
            for c in n.children:
                walk(c)

        walk(opt)
        for s in scans:
            cols = uc.get(id(s))
            lines.append(
                f"  column pruning on {os.path.basename(s.path)}: "
                f"{'all columns' if cols is None else sorted(cols)}"
            )
        lines.append(f"  predicate pushdown: {'on' if self.config.predicate_pushdown else 'off'}")
        lines.append(f"  adaptive shuffle: {'on' if self.config.adaptive else 'off'}")
        if self.config.adaptive and self.config.broadcast_threshold_bytes > 0:
            mb = self.config.broadcast_threshold_bytes / (1 << 20)
            lines.append(f"  broadcast join threshold: {mb:.1f} MB")
        return "\n".join(lines)

    def close(self):
        if self._own_scheduler and hasattr(self.scheduler, "shutdown"):
            self.scheduler.shutdown()
        shutil.rmtree(self.shuffle_dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
