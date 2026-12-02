# PyFlow Technical Guide

This guide is a plain-language map of the repository: what PyFlow is for, how a query
moves through the engine, what the main functions do, what has been measured, and where
the current limitations are. It is written for someone who is new to the codebase.

## 1. PyFlow in one minute

PyFlow is a small, pure-Python DataFrame engine for learning about query execution. You
describe a query with familiar operations such as `filter`, `join`, and `groupby`. PyFlow
records those operations first, then optimizes and executes them in chunks using worker
threads, worker processes, or optional TCP workers.

The project is about making engine ideas understandable and testable: lazy query plans,
parallel CSV reads, shuffles, adaptive partition sizing, skew handling, spilling,
telemetry, and an advisor that estimates whether a workload fits a memory budget. It is
not positioned as a faster replacement for pandas or DuckDB; the benchmarks show that a
pure-Python engine is slower for many single-machine analytics workloads.

The installable package version is currently `0.3.0`. The S0.1 closeout work adds and
calibrates the memory-advisor model on the feature branch; it does not change that package
version.

## 2. Run a small query

```python
from pyflow import DataFrame, Executor, PyFlowConfig

config = PyFlowConfig(n_workers=2, use_processes=False)
orders = DataFrame.read_csv("orders.csv")
users = DataFrame.read_csv("users.csv")

query = (
    orders.join(users, on="user_id", how="left")
    .filter(orders["amount"] > 0)
    .groupby("region")
    .agg(revenue=("amount", "sum"), order_count=("*", "count"))
    .sort("revenue", ascending=False)
    .limit(10)
)

query.explain()
print(query.preflight(sample_fraction=0.02).summary())

with Executor(config=config) as engine:
    rows = query.collect(engine=engine)
    print(rows)
```

`read_csv` and the transformations build a plan; they do not immediately process every
row. `explain()` and `preflight()` inspect that plan. `collect()`, `count()`, `head()`,
and `show()` are actions that cause execution. `collect()` returns Python dictionaries
and therefore materializes the final result in the driver process.

## 3. The query path, step by step

```text
DataFrame calls
    ↓ build
PlanNode tree
    ↓ optimize and prune unused CSV columns
Executor divides the tree into stages
    ↓ make module-level tasks
Scheduler runs tasks on threads, processes, or TCP workers
    ↓ read and transform columnar Chunks
Partitions and shuffle Blocks stay in memory or spill to files
    ↓ collect/count/show
Python result or count
```

### 3.1 The DataFrame API builds a plan

Each transformation returns a new `DataFrame` whose root points to a new `PlanNode`.
For example, `df.filter(...).select(...)` adds `Filter` and `Project` nodes. This is
lazy: no output rows are produced until an action is requested.

`Column` objects created by `df["amount"]` build expression predicates such as
`df["amount"] > 0`. The predicate reports which columns it needs so the planner can avoid
reading unrelated CSV columns.

### 3.2 The optimizer rewrites safe operations

`optimizer.optimize()` creates an equivalent plan with several useful rewrites:

- Pushes filters closer to CSV scans so fewer rows reach expensive stages.
- Folds redundant `Project` nodes.
- Rewrites `sort(...).limit(n)` to `TopN`, which keeps only the best `n` rows per
  partition before the final merge.
- Keeps filters in place when moving them would change join, NULL, or distinct semantics.

The executor uses the optimizer when `predicate_pushdown=True`. Column pruning is a
separate pass controlled by `column_pruning`.

### 3.3 CSV input is split into chunks

`io.plan_scan()` reads the header, infers a consistent type per column, and divides
ordinary CSV files into byte ranges. Each range starts at a record boundary and can be
read independently. When quoted fields span multiple lines, PyFlow uses a sequential
fallback because a physical byte split would not be safe.

The scanner yields `Chunk` objects. A `Chunk` is column-oriented:
`{"column_name": [value, ...]}`. This makes filtering and projection operate on whole
Python lists rather than constructing one dictionary per row. User row functions and
the final `collect()` convert to and from row dictionaries where needed.

### 3.4 Narrow operations run together

`filter`, `select`, `map`, and `with_column` are narrow operations: they do not need to
compare rows from different partitions. The two UDF methods run once per chunk and receive
that chunk as a list of row dictionaries, not one callback per individual row.
`with_column` must return one value per input row. `Executor._split()` groups adjacent narrow
operations into a pipeline, and `tasks.stage_task()` streams each source chunk through
that pipeline into a sink. Intermediate results do not need to travel through the driver.

### 3.5 Wide operations exchange data

`groupby`, joins, `repartition`, `distinct`, and global sort need data from multiple
input partitions. They use map and reduce stages:

1. Map tasks hash rows or partial aggregate states into fine-grained buckets.
2. The driver reads bucket sizes and chooses reduce groups.
3. Reduce tasks merge aggregates, join matching buckets, deduplicate rows, or sort ranges.

`hashing.stable_hash()` is used for shuffle keys. Python's normal string hash can change
between processes, which would send equal keys to different buckets.

### 3.6 Adaptive work sizing, skew, and memory

When adaptive execution is enabled, `plan_groups()` combines small adjacent buckets and
targets enough reduce work for the available workers. For skewed joins,
`is_skewed()` compares a bucket to the median non-empty bucket and an absolute size
threshold. `split_block_chunks()` can divide a large block further when it contains
multiple chunks.

`memory_budget_bytes` is a soft per-run target shared across workers. The engine converts
it to a per-task budget, flushes map-side state, and uses Grace-style disk partitioning
for large aggregate and join reducers. External merge sort writes sorted runs to disk;
`TopN` instead keeps a bounded heap. Runtime objects, interpreter overhead, and
serialization buffers mean this is not a hard process-memory cap. Remote workers do not
share the driver's filesystem, so local spill-based behavior is not available in remote
mode.

### 3.7 Scheduling and recovery

`LocalScheduler` uses either a thread pool or a spawn-based process pool. It retries task
errors and rebuilds a broken process pool so lost tasks can be retried. `RemoteScheduler`
uses pull-based TCP worker connections: an available worker asks for another task, and
in-flight work can be retried when a connection dies.

Remote mode sends pickled task functions, arguments, and results. A shared token enables
HMAC authentication of frames, but it does not encrypt traffic or make pickle safe.
Only connect workers on networks you trust.

## 4. Public API: what the main methods do

| API | What it does |
|---|---|
| `DataFrame.read_csv(path, ...)` | Create a lazy CSV scan. `chunk_size`, `delimiter`, and `multiline` tune reading; `config` associates a config with the frame. |
| `df["column"]` | Create a `Column` expression for filters. |
| `filter(predicate)` | Keep rows whose predicate is true. |
| `select(*columns)` | Keep only named columns; accepts individual names or a list/tuple. |
| `map(fn)` | Apply a batch UDF to a list of row dictionaries and return transformed rows; the function must be picklable for worker execution. |
| `with_column(name, fn)` | Add a column using a batch UDF over row dictionaries; return one value for each input row. |
| `limit(n)` | Return at most `n` rows globally; the pipeline can stop scanning once enough rows are read. |
| `groupby(*keys)` | Start a grouped aggregation. |
| `agg(...)` | Aggregate without group keys on a `DataFrame`, or aggregate by the keys on `GroupByFrame`. Supports `sum`, `count`, `mean`, `min`, and `max`. |
| `GroupByFrame.count()` | Convenience method that counts rows in each group. |
| `join(other, on, how="inner", num_partitions=None)` | Hash join on one or more columns. `how` may be `inner`, `left`, `right`, or `outer`; NULL keys do not match. |
| `repartition(n)` | Hash-distribute input rows into a requested number of partitions. |
| `sort(*keys, ascending=True, num_partitions=None)` | Distributed external sort; `sort_values` is an alias. |
| `distinct(*cols, num_partitions=None)` | Remove duplicate rows, using all columns or the selected subset. `drop_duplicates` is an alias. |
| `preflight(sample_fraction=0.0, ai_audit=False, config=None, stats=False)` | Inspect a query without full execution, or run a bounded CSV sample for a memory estimate. |
| `auto_config(available_ram_gb=4.0, n_workers=None, sample_fraction=0.02)` | Use a sample to recommend workers, memory budget, chunk size, and broadcast threshold. The recommendation comes from rules, not the LLM. |
| `stats(columns, approx=True)` | Estimate distinct non-NULL values with HyperLogLog by default; `approx=False` computes exact counts and uses more memory. |
| `collect(engine=None)` | Execute and return all result rows as Python dictionaries. |
| `count(engine=None)` | Execute and count rows without returning all rows to the caller. |
| `head(n=5, engine=None)` / `show(n=10, engine=None)` | Execute a limited query; `show` prints a simple table. |
| `explain(engine=None)` | Print and return the plan/execution explanation. |
| `to_pandas(engine=None)` | Collect results and construct a pandas DataFrame; pandas is an optional dependency for this method. |
| `stop()` | Shut down the shared default executor and its worker pool. |
| `get_config()` / `set_config(**kwargs)` | Read or change the shared default `PyFlowConfig`. |

`DataFrame.last_preflight_report` holds the report from the most recent `auto_config()`
call. For explicit control, pass an `Executor` to an action, for example
`query.collect(engine=engine)`.

## 5. The preflight advisor, telemetry, and optional AI

### Static analysis

`analyze_plan_static()` examines the plan structure and CSV headers. It can warn about
missing columns, Cartesian joins, outer-join NULL behavior, expensive barriers, and
callable UDF source patterns such as heavyweight imports. It does not execute the query
or read the full CSV data.

### Sampled memory estimate

With `0 < sample_fraction <= 1`, `run_sample_preflight()` first runs static analysis,
then builds deterministic nested samples in a temporary directory. It executes those
samples locally with one thread and disables telemetry for the probe. It records sample
input/output rows and fan-out, then estimates stage memory using operator-aware logic
instead of multiplying one small sample peak by the reciprocal sample fraction for every
operator. `GroupByAggregate` and `Join` receive their own cardinality/build-side
adjustments.

The report includes a peak estimate and range. The displayed range confidence is
`1 / (1 + log2(high / low))`: it measures how narrow the reported interval is; it is not
a probability that the estimate is correct. The S0.1 validation results below show why
the range and the workload shape still matter.

`auto_config()` uses the high end of the estimated range when possible, reserves
approximately 1.5× headroom, applies an available-RAM cap, and computes practical
worker, chunk, and broadcast settings. It is a heuristic starting point, not a guarantee.

### Execution telemetry

Set `PyFlowConfig(telemetry_path="runs.jsonl")` to append one JSON object per execution.
Records include status, optimized operator counts, chosen join strategy, output rows,
spill metrics, task timings, and worker/budget settings. With `telemetry_path=None`, the
engine skips the telemetry file work.

### Deterministic execution gate

Set `PyFlowConfig(preflight_enabled=True)` to enforce preflight automatically before
`Executor.eval()` and `Executor.count()`. The gate runs static checks and, when configured,
a bounded sample. Missing source files and known missing-column references are explicit
blocking issues. A `TOO_SMALL` memory verdict blocks execution; `UNCERTAIN` and
`STATIC_ONLY` are blocked according to the configured policy. A blocked job raises
`PreflightBlockedError`, which carries the complete report and blocker list. The report
cache is keyed by the plan, input file metadata, and engine configuration so changed inputs
or settings trigger a fresh check.

The gate is opt-in for backwards compatibility. The local sample executor disables the gate
for its own probe tasks to avoid recursion. AI-generated text is never used as the gate's
decision source.

### Optional local LLM auditor

`ai_audit=True` calls the optional auditor in `ai_auditor.py`. Install it with
`pip install "pyflow[ai]"`; Transformers and Torch are imported only when the audit is
requested. The local model receives the report and available UDF source snippets and
returns explanatory recommendations. It does not choose configuration values or alter a
plan. The model may require a large download on first use; review its advice rather than
treating generated text as a correctness guarantee.

## 6. Repository map and function guide

The tables below cover the public API and the internal functions that define execution
behavior. Tiny formatting, conversion, and nested closure helpers are intentionally
grouped with their parent function rather than documented line by line.

### Core query path

| File | Main classes/functions | Responsibility |
|---|---|---|
| [`pyflow/__init__.py`](../pyflow/__init__.py) | `DataFrame`, `Executor`, `PyFlowConfig`, `PreflightReport`, `WorkerServer`, `RemoteScheduler`, `LocalScheduler`, `Task`, `TaskResult`, `stop()` | Defines the convenient package-level imports and version. |
| [`pyflow/dataframe.py`](../pyflow/dataframe.py) | `DataFrame`, `GroupByFrame`, `_default_engine()`, `stop()`, `_ensure_picklable()` | User API. Transform methods create plan nodes; action methods call the executor. `GroupByFrame.agg()` and `.count()` finish group-by expressions. |
| [`pyflow/plan.py`](../pyflow/plan.py) | `PlanNode`, `ScanCSV`, `Filter`, `Project`, `MapRows`, `WithColumn`, `Limit`, `GroupByAggregate`, `Join`, `Repartition`, `Sort`, `TopN`, `Distinct` | Node types that represent the query tree. `PlanNode.tree()` and each node's `label()` help render it. |
| [`pyflow/predicate.py`](../pyflow/predicate.py) | `Predicate`, `Comparison`, `IsIn`, `IsNull`, `And`, `Or`, `Not`, `ExprPredicate`, `CallablePredicate`, `Column`, `_coerce()` | Creates and evaluates column conditions; `columns()` tells the planner which inputs a condition needs. |
| [`pyflow/optimizer.py`](../pyflow/optimizer.py) | `optimize()`, `_push_filter()`, `_push_conjuncts()`, `_clone_with()` | Rewrites a plan while preserving query results. The schema helpers determine whether rewrites are safe. |
| [`pyflow/executor.py`](../pyflow/executor.py) | `Executor.eval()`, `.count()`, `._begin()`, `._eval()`, `._groupby()`, `._join()`, `._shuffle_join()`, `._broadcast_join()`, `._sort()`, `._topn()`, `._distinct()`, `.explain()`, `.close()` | Chooses and runs execution stages, tracks metrics, cleans temporary data, and optionally writes telemetry. |
| [`pyflow/tasks.py`](../pyflow/tasks.py) | `stage_task()`, `reduce_agg_task()`, `broadcast_join_task()`, `reduce_join_task()`, `reduce_distinct_task()`, `topn_map_task()`, `sort_local_task()`, `range_partition_task()`, `reduce_sort_task()`, `timed()` | Worker-side implementations. `CollectSink` and `BucketSink` keep outputs in memory or spill files; helper functions stream, hash, merge, or sort the records. |
| [`pyflow/chunk.py`](../pyflow/chunk.py) | `Chunk` | Columnar unit of reading, transformation, and memory accounting. Its methods create, slice, filter, concatenate, and convert chunks to/from rows. |

### Data, memory, and execution support

| File | Main classes/functions | Responsibility |
|---|---|---|
| [`pyflow/io.py`](../pyflow/io.py) | `read_header()`, `infer_types()`, `plan_scan()`, `iter_range_chunks()`, `iter_csv_chunks()` | Reads CSV headers/types, plans byte ranges, and streams chunks. Private conversion helpers handle blanks, ragged records, and multiline fallback. |
| [`pyflow/config.py`](../pyflow/config.py) | `PyFlowConfig`, `get_config()`, `set_config()` | Holds and validates worker, chunk, shuffle, spill, telemetry, and AI model settings. `.copy()` makes a validated config variant. |
| [`pyflow/scheduler.py`](../pyflow/scheduler.py) | `Task`, `TaskResult`, `LocalScheduler` | Runs tasks on local threads or spawned processes, retries task failures, and rebuilds a broken process pool. |
| [`pyflow/distributed.py`](../pyflow/distributed.py) | `WorkerServer`, `RemoteScheduler`, `_send()`, `_recv()`, `_hello()` | Provides TCP workers, framed task/result messages, pull scheduling, retry handling, and optional HMAC authentication. |
| [`pyflow/aggregations.py`](../pyflow/aggregations.py) | `init_state()`, `partial_aggregate()`, `merge_into()`, `finalize()`, `normalize_specs()` | Defines supported aggregate states and turns user aggregation syntax into worker-ready instructions. |
| [`pyflow/hashing.py`](../pyflow/hashing.py) | `stable_hash1()`, `stable_hash()` | Produces process-stable hashes so equal keys go to the same shuffle bucket on every worker. |
| [`pyflow/stats.py`](../pyflow/stats.py) | `gee_ndv()`, `HyperLogLog` | Estimates distinct counts. GEE gives sampled lower/point/upper estimates; HyperLogLog offers a compact approximate count. |

### Advisor, tests, and benchmarks

| `pyflow/ml/` | `DecisionTreeClassifier`, `RandomForestClassifier`, `Pipeline`, `PipelineModel`, `train_test_split()` | Experimental pure-Python classification library. Independent tree fitting is scheduled through PyFlow; MLlib 0.1 collects the training dataset on the driver. See [MLLIB.md](MLLIB.md). |
| File/folder | Main classes/functions | Responsibility |
|---|---|---|
| [`pyflow/preflight.py`](../pyflow/preflight.py) | `PreflightReport`, `analyze_plan_static()`, `inspect_udf_callable()`, `extract_udf_sources()`, `run_sample_preflight()`, `_model_components()`, `auto_config()` | Static checks, sample construction/execution, memory-range model, UDF checks, and rules-based config recommendation. |
| [`pyflow/ai_auditor.py`](../pyflow/ai_auditor.py) | `build_audit_prompt()`, `run_ai_audit()` | Builds a concise report-grounded prompt and lazily calls a local Hugging Face text-generation pipeline. |
| [`pyflow/_testing.py`](../pyflow/_testing.py) | `flaky()`, `crash_once()`, `always_fail()`, `slow()`, `echo()` | Test-only functions for retries, crash recovery, timing, and task transport. |
| [`tests/`](../tests/) | API, scan, correctness, adaptive, spill, process, fault, stats, preflight, and replay tests | Checks public behavior against references, multiple execution modes, injected failures, and calibration acceptance rules. |
| [`benchmarks/`](../benchmarks/) | `gen_data.py`, `run_case.py`, `bench_suite.py`, `calibrate_preflight.py` | Generates repeatable data, runs engine comparisons, asserts plan-result equivalence, and calibrates the memory estimator. |
| [`docs/RESULTS.md`](RESULTS.md), [`docs/VALIDATION.md`](VALIDATION.md) | measurements and test methodology | Records performance data, evidence, test coverage, and known validation gaps. |

### Important helper functions in the worker layer

- `new_path()` allocates unique spill-file names; `iter_pickles()` reads trusted internal
  temporary spill records.
- `stage_task()` runs one source partition through narrow operations and a sink.
  `_op_gen()` implements individual pipeline steps; `_source_chunks()` opens CSV ranges
  or existing partitions.
- `_key_hashes()` and `_shuffle_rows()` route records to buckets. `_agg_map()` combines
  aggregate states before shuffle; `reduce_agg_task()` merges them and can Grace-partition
  oversized state.
- `join_schema()` defines output column names; `_join_inmem()` performs an in-memory hash
  join; `_grace_split_rows()` and `reduce_join_task()` implement the spillable shuffle
  join path.
- `_distinct_map()` and `reduce_distinct_task()` perform hash-based deduplication.
- `_sort_key_tuple()` handles sort directions and NULL ordering;
  `_external_sort_rows()` writes sorted runs and merges them; sampling and range-partition
  tasks distribute work before reducers finish each ordered range.
- `timed()` measures wall and thread-CPU time around a worker task and temporarily pauses
  cyclic garbage collection while that task runs.

### Other function groups

- **Plan and predicates:** `PlanNode.tree()` and each node's `label()` render the plan.
  Predicate `mask()` methods evaluate conditions; `columns()` reports referenced columns;
  `rename_columns()` supports safe optimizer rewrites. `Column` comparison operators and
  `.isin()`, `.isnull()`, and `.notnull()` build those predicates. `And`, `Or`, and `Not`
  combine them.
- **Optimization:** `optimize()` recursively rewrites the plan. `_split_conjuncts()` and
  `_combine_conjuncts()` separate and rebuild AND conditions; `_schema_of()` and
  `_clone_with()` support schema-safe rewrites; `_push_filter()` and
  `_push_conjuncts()` move filters when semantics allow.
- **Execution planning:** `schema_of()` predicts output columns;
  `compute_usecols()` determines which CSV columns are needed;
  `coalesce_target()` and `plan_groups()` choose reduce partitions;
  `split_blocks()` and `split_block_chunks()` divide skewed work; `is_skewed()` detects
  large buckets. `Executor._submit()` dispatches tasks, `_record()` stores stage metrics,
  and `_cleanup()` removes temporary shuffle files.
- **CSV helpers:** `read_header()` finds names and the data offset; `infer_types()` chooses
  consistent column types; `plan_scan()` builds safe byte ranges;
  `_has_multiline_quotes()` selects the sequential fallback;
  `iter_range_chunks()` and `iter_csv_chunks()` stream data;
  `_convert()` converts text values and treats empty cells as NULL-like `None`.
- **Aggregates and statistics:** `normalize_specs()` accepts user aggregation syntax;
  `init_state()`, `partial_aggregate()`, `merge_into()`, and `finalize()` implement the
  map/combine/reduce lifecycle. `gee_ndv()` estimates distinct-count bounds from a sample.
  `HyperLogLog.add()`, `.merge()`, `.estimate()`, and `.count()` maintain and read a
  compact approximate distinct counter.
- **Preflight:** `inspect_udf_callable()` checks callable source;
  `extract_udf_sources()` gathers bounded snippets;
  `analyze_plan_static()` finds structural risks;
  `_sample_csv_pair()` and `_measure_sample()` create and measure samples;
  `_model_components()` estimates stage working sets;
  `_range_confidence()` maps interval width to the displayed score;
  `_auto_config_with_report()` builds the recommendation and report.
- **Schedulers and workers:** `LocalScheduler.run()` executes task batches and retries
  failures; `.shutdown()` stops its pool. `WorkerServer.start()` accepts TCP tasks and
  `.stop()` closes the service. `RemoteScheduler.run()` assigns work to available
  connections and requeues work after failures. `_send()` and `_recv()` frame messages;
  when configured, they verify HMAC before unpickling.
- **Test utilities:** `_testing._first_time()` manages a test marker;
  `flaky()`, `crash_once()`, `always_fail()`, and `slow()` simulate retry/failure cases;
  `echo()` checks task transport.

## 7. What has been achieved, and what is not yet proven

### Implemented and tested

- Lazy DataFrame query construction, optimized plans, parallel CSV range scans, column
  pruning, fused pipelines, and four join types.
- Adaptive broadcast joins, adaptive shuffle partition coalescing, skew splitting,
  memory-budget-driven spilling, external sort, Top-N, and distinct.
- Local thread/process schedulers, TCP workers, retry and recovery paths, and optional
  JSONL execution telemetry.
- Static preflight analysis, sampled memory estimates with ranges, a rules-based
  `auto_config()`, optional local AI explanations, and distinct-count statistics.
- The S0.1 closeout suite passed **208 tests**; the S0.2 preflight/MLlib branch now
  passes **241 tests** on Windows. See [`docs/VALIDATION.md`](VALIDATION.md) for the
  current runtime, validation commands, methodology, and defects caught.

### Measured results and honest caveats

- The original 12-shape preflight calibration matrix passed after a correction chosen from
  that matrix: 12/12 measured peaks fell inside reported ranges, 12/12 point estimates
  were within 2×, estimates were stable across sample fractions, and there were no false
  `OPTIMAL` verdicts.
- The 200,000-row S0.1 replay test uses a 64.688% hot key, outer join, aggregation,
  sort/limit, and a pandas-importing UDF. Its sizing, sample-stability, recommendation,
  and optimizer-equivalence assertions passed.
- The independent hold-out did **not** meet its thresholds after the one permitted
  retune: range coverage 4/5, point estimates within 2× 3/5, sample stability 4/5, and
  zero false `OPTIMAL` verdicts. The failures are documented in
  [`docs/RESULTS.md`](RESULTS.md); the hold-out was not tuned again.
- The project's Kaggle run, reported by the project author, measured a 1.85× speedup
  (3.818 s to 2.070 s) and 69.6% lower Python heap peak (14,721,310 B to 4,469,976 B)
  for its baseline versus optimized query. This is a reported run, not a claim that PyFlow
  beats pandas or DuckDB generally.
- PyFlow is a learning/research engine, not a production substitute for mature
  columnar/database engines. It is Python-object-heavy, supports CSV rather than Parquet,
  has no window operators, returns unordered rows unless explicitly sorted, and local
  spilling depends on a shared filesystem. Preflight estimates are workload-sensitive,
  and sampled estimates are not hard memory guarantees.

For the full numbers and measurement conditions, read
[`docs/RESULTS.md`](RESULTS.md). For behavior and edge-case coverage, read
[`docs/VALIDATION.md`](VALIDATION.md).

## 8. Suggested reading order

1. [`README.md`](../README.md) for installation and a first query.
2. [`pyflow/dataframe.py`](../pyflow/dataframe.py) for the public API.
3. [`pyflow/plan.py`](../pyflow/plan.py) and [`pyflow/optimizer.py`](../pyflow/optimizer.py)
   for how a query is represented and rewritten.
4. [`pyflow/executor.py`](../pyflow/executor.py), [`pyflow/tasks.py`](../pyflow/tasks.py),
   and [`pyflow/scheduler.py`](../pyflow/scheduler.py) for how it runs.
5. [`pyflow/preflight.py`](../pyflow/preflight.py) for the advisor and estimator.
6. [`docs/RESULTS.md`](RESULTS.md) and [`docs/VALIDATION.md`](VALIDATION.md) for measured
   outcomes, tests, and limitations.
