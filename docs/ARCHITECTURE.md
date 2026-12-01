# PyFlow 0.3 — Architecture

For the public API, module-by-module function guide, end-to-end query flow, and current
validation results, start with [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md). This page focuses
on the execution mechanics.

## Layers

```
DataFrame API (lazy)  ──►  logical plan (PlanNode tree)
                                  │  Executor.eval / count
                                  ▼
        column pruning  ─►  stage planner (fuse narrow ops, cut at shuffles)
                                  │  tasks (picklable, module-level, in tasks.py)
                                  ▼
        LocalScheduler (thread/process pool)   |   RemoteScheduler (TCP workers)
                                  │
                                  ▼
        Partition = in-memory Chunks and/or spill files      Block = one map output
```

## Execution model

**Pipelines (narrow stages).** `filter`, `select`, `map`, `with_column` are *fused*
with their source into one streaming task per partition:

    CSV byte-range  →  filter  →  project  →  …  →  sink

Each step is a generator over `Chunk`s, so a task holds ~one chunk at a time and the
driver never sees intermediate data. (v0.1 round-tripped every partition through the
driver between operators.)

**Scan.** The CSV is cut into byte ranges that start on line boundaries; each worker
reads its own range. Column types are inferred once per file from a sample so every
chunk has consistent types. Files with multi-line quoted fields are detected and
scanned sequentially instead.

**Column pruning.** `compute_usecols` walks the plan top-down and tells each scan
which columns anything downstream can read; unneeded columns are never converted.
Opaque user code (`map`, `with_column`, callable predicates) disables pruning below it.

**Wide stages (shuffle).** `groupby`, `join`, `repartition` run as

    map stage:    pipeline → (partial-aggregate | hash-partition rows) → B buckets
    exchange:     driver reads the *sizes* of each bucket (not the data)
    plan:         choose reduce partitions from measured sizes
    reduce stage: merge / join, one task per planned partition

The bucket hash is `hashing.stable_hash` (CRC32 for strings, value hash for numbers).
Python's built-in `hash()` of `str` is randomised per process, so it **cannot** be used
when different worker processes must agree on where a key goes.

## Adaptive execution (after Spark AQE)

Map tasks hash into many small buckets (`initial_buckets`, default 64). With the real
bucket sizes in hand, `plan_groups` merges **contiguous** buckets into reduce
partitions of about `clamp(total / n_workers, min_partition_bytes, target_partition_bytes)`:

* a tiny shuffle collapses to one task instead of 200 mostly-empty ones;
* a medium one still gets ≥ `n_workers` tasks (parallelism first);
* a large one is capped at the advisory size.

**Skew join.** A bucket is skewed if its size is > `skew_factor` × the median
non-empty bucket and > `skew_min_bytes`. Its *left* blocks are split over k tasks
(largest-first onto the lightest piece) and the right side is replicated to each —
correct for inner and left joins because every left row is processed exactly once.
For inner joins a skewed *right* bucket is split and the left replicated instead.
Splitting granularity is one map-task block; a hot key concentrated in one block
cannot be divided.

## Memory-aware execution

`memory_budget_bytes` is divided evenly among workers (`task_budget`). Enforced at
three points, all falling back to disk instead of growing:

1. **Map side.** The combiner table is flushed into buckets when it passes half the
   budget; bucket buffers spill to per-bucket files when they pass the budget.
2. **Reduce side (Grace partitioning).** If a reducer's input is larger than its
   budget it is re-partitioned by a *second, independent* hash into k = ⌈size/budget⌉
   sub-buckets on disk and processed one sub-bucket at a time. Aggregation re-partitions
   partial states; joins re-partition both sides.
3. **Outputs.** A task output larger than the budget (or `inline_result_bytes` in
   process mode) is written to a file and the `Partition` holds the path.

Sizes are *estimates* (sampled `sys.getsizeof` for chunks; a per-group constant for
aggregation tables), so the budget is a target, not a hard cap: the interpreter, the
chunk being processed and unpickling buffers are on top of it. A global aggregate
(no keys) has O(1) state and is never spilled.

## Fault tolerance

* **Task errors** are retried up to `max_retries`; the final traceback is surfaced.
* **Worker process death** (OOM-kill, segfault) breaks a `ProcessPoolExecutor`;
  `LocalScheduler` rebuilds the pool and re-runs the lost tasks.
* **Remote workers** are pulled from a shared queue by per-connection threads. A dead
  connection re-queues its in-flight task for the survivors; a task that keeps killing
  connections is abandoned after a bound, and if no worker is left the remaining tasks
  fail instead of hanging. `task_timeout` guards against a hung (not dead) worker.
* Recovery is recomputation: tasks are deterministic functions of their input, and
  upstream partitions stay addressable until the consuming stage succeeds.
  Files from a failed attempt are cleaned up when the engine closes.

## Security

Tasks and results are pickled, and **unpickling executes code**. Run workers only on
networks you control. Workers bind to 127.0.0.1 by default; a shared `token` makes both
sides HMAC-SHA256-sign every frame and verify *before* unpickling, and a 4-byte
handshake rejects an auth-mode mismatch at connect time. That authenticates peers; it
does not encrypt traffic or sandbox tasks. `ExprPredicate` strings are `eval`'d without
builtins — a convenience, not a security boundary.

## Known limitations

* Pure-Python processing is generally slower than mature columnar/database engines for
  single-machine analytical queries (see `docs/RESULTS.md`).
* CSV input only; no Parquet or window operators. Inner/left/right/outer hash joins,
  external sort, Top-N, and distinct are supported. Output row order is unspecified unless
  a sort is requested.
* Remote mode has no shared filesystem, so shuffle blocks travel through the driver
  and memory-budget spilling is disabled there.
* Reduce-side spilling needs a shared filesystem (local pools only).
* Skew splitting cannot divide a hot key that sits entirely inside one map block.
* A driver-side `collect()` materialises the whole result as Python dicts.
