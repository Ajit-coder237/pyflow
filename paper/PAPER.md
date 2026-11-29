# PyFlow: Adaptive Shuffle Planning and Budgeted Spilling in a Lightweight Python Data-Processing Engine

**Author:** _your name_ · **Course:** MDS final-year project · **Status:** draft v0.2,
matches PyFlow 0.2.0. Every number here is reproducible with `benchmarks/` and is also
in `docs/RESULTS.md`, together with its caveats.

## Abstract

General-purpose engines such as Spark pay fixed costs (JVM start-up, many tiny tasks,
unbounded intermediate state) that matter on small and medium workloads and constrained
hardware. We present PyFlow, a readable pure-Python engine with a lazy DataFrame API,
fused streaming pipelines, parallel byte-range CSV scan, and a hash-shuffle for group-by
and join. Our contributions are (1) **adaptive shuffle planning**: map tasks write many
fine-grained buckets whose *measured* sizes drive partition coalescing and skew-join
splitting, and (2) **budgeted execution**: map output, reducers and task results spill to
disk through Grace-style partitioning under a memory budget. On a 1M-row benchmark on a
single-core VM, adaptive coalescing cut a tiny group-by from 200 reduce tasks to 1
(42 ms → 4 ms); skew splitting halved the longest reduce task (0.23 s → 0.11 s of CPU)
with no extra total work; and a 16 MB budget reduced peak memory of a 1M-key aggregation
by 52 % (250 → 120 MB) for ~8 % more time. PyFlow is **not** faster than pandas or
DuckDB on one machine (1.0–4× and 5–25× slower respectively); we report this plainly and
argue the contribution is the mechanisms and their measured trade-offs.

## 1. Motivation and hypotheses

On a laptop or small cluster, cost comes from (i) task-count overhead when shuffle
partitioning is fixed ahead of time, (ii) a few oversized tasks when keys are skewed,
(iii) uncontrolled intermediate memory, and (iv) recovery from lost workers. We test:

* **H1** Planning reduce partitions from measured bucket sizes beats a fixed count.
* **H2** Splitting an oversized join bucket shortens the stage's critical path.
* **H3** Enforcing a budget with partition-and-spill trades bounded extra time for large memory savings.
* **H4** Pruning columns the plan never reads reduces time and memory.
* ~~H5~~ *A lightweight Python engine is lighter than a JVM engine on small data.* **Not tested** — Spark was unavailable in our environment; this is future work.

## 2. Related work and what we borrowed

* **Spark AQE** coalesces small post-shuffle partitions toward an advisory size and
  splits/replicates skewed join partitions detected relative to the median
  (Spark SQL performance-tuning guide, §Adaptive Query Execution). We adopt the same
  rules in a small engine and measure them in isolation (E2, E3).
* **Out-of-core hash operators.** DuckDB's external aggregation and the "Saving Private
  Hash Join" line of work partition by hash so that work proceeds one partition at a
  time and degrades gradually rather than failing. Our reducers use the same idea
  (a second, independent hash into k = ⌈size/budget⌉ disk sub-buckets).
* **Dask / RDDs** motivate lineage-style recomputation as the recovery model; our tasks
  are deterministic functions of their inputs.

## 3. Design (summary; see `docs/ARCHITECTURE.md`)

1. **Pipelines.** Narrow operators are fused with the scan into one streaming task per
   byte range; memory is bounded by the chunk, and the driver never sees intermediate data.
2. **Shuffle.** Map tasks hash into B = 64 buckets with a *process-stable* hash
   (CPython randomises `str` hashing per process, so built-in `hash()` would misroute keys
   between worker processes). Sizes are reported to the driver.
3. **Adaptive planning.** Contiguous buckets merge into reduce partitions of about
   `clamp(total / n_workers, 1 MB, 64 MB)`. A bucket larger than 3× the median
   non-empty bucket (and > 8 MB) has its left blocks split across k tasks while the right side
   is replicated (inner joins may split the right instead).
4. **Budgeted execution.** Task budget = total / workers, enforced on the map-side
   combiner table, per-bucket buffers, reducer inputs (Grace) and task outputs. Chunk
   size shrinks under a budget because the CSV reader holds raw rows before pruning.
5. **Column pruning** flows through filters, projections, aggregations and joins
   (with correct `_right` collision renaming), validated differentially against the unpruned plan.
6. **Fault tolerance.** Retries; rebuilding a broken process pool; pull-based TCP
   scheduling that re-queues a dead worker's task; HMAC-authenticated frames.

## 4. Evaluation

Setup: 1 vCPU, 4 GB, Python 3.12, synthetic CSV (1M rows × 9 cols). Full tables, medians
and caveats in `docs/RESULTS.md`.

| Experiment | Result |
|---|---|
| E2 coalescing (tiny group-by) | 200 static tasks 42 ms · 64 static 15 ms · **adaptive 1 task, 4 ms** |
| E3 skew join (80 % hot key) | longest reduce task 0.23 s → **0.11 s** CPU; total CPU 0.29 → 0.28 s |
| E4 budget (1M-key group-by) | 250 MB → **120 MB** (16 MB budget), 6.4 s → 6.9 s |
| E5 column pruning | 2.54 s → **1.47 s**, 85 → 63 MB |
| E1 vs baselines | PyFlow 1.0–4× pandas, 5–25× DuckDB; lowest memory on streaming queries |
| vs original v0.1 (300k rows) | group-by 2.30 → 0.51 s; join 4.82 → 0.77 s; 261 → 85 MB |

**Interpretation.** H1, H3 and H4 are supported on this setup. H2 was initially
supported *in the critical-path model* on 1 core (1.32 s vs 1.39 s). A subsequent
multi-core evaluation on an 8-CPU Windows machine (300k rows, Python 3.13.5,
`benchmarks/results/v3_multicore.json`) confirms real wall-clock parallel speedup:
`groupby_highcard` scales from 70.41 s (1 worker) to **20.27 s (4 workers, 3.47×)**,
and `skew_join` scales from 18.04 s (1 worker) to **4.09 s (4 workers, 4.41×)**.
Additionally, v0.3's `TopN` fusion (`sort().limit(20)`) cuts sort latency from 5.49 s
to **1.75 s (3.14×)**. The memory budget remains a soft target: RSS cannot fall below
the interpreter baseline of driver + workers.

## 5. Threats to validity

* **Multi-core saturation.** Process-mode scaling flattens beyond 4 workers on an 8-CPU
  machine (3.47× at 4 workers vs 3.33× at 8 workers) due to pickle IPC and spawn overhead.
* **Single machine, synthetic data, one query shape per experiment.** Skew is a single
  hot key; real skew is more varied.
* **Soft memory model.** Sizes are estimates calibrated with `tracemalloc` on CPython 3.12;
  another interpreter version will differ.
* **No Spark baseline;** distributed mode was tested on loopback only.
* The benchmark harness and engine were written by the same author; tests include an
  independent reference implementation to limit confirmation bias.

## 6. Future work

Multi-machine scaling runs; a Spark/Dask baseline; row-level skew splitting (salting)
for hot keys within a single row group; columnar typed arrays (`array`, NumPy) to cut
per-value overhead; window operators; a shared-storage shuffle service so remote mode
can spill; Parquet input.

## References

* Apache Spark, *SQL Performance Tuning — Adaptive Query Execution*, https://spark.apache.org/docs/3.5.6/sql-performance-tuning.html
* Databricks, *Adaptive query execution*, https://docs.databricks.com/optimizations/aqe
* DuckDB, *No Memory? No Problem. External Aggregation in DuckDB* (2024), https://duckdb.org/2024/03/29/external-aggregation.html
* *Saving Private Hash Join* (VLDB), DuckDB library page, https://duckdb.org/library/saving-private-hash-join-vldb/
* DuckDB, *Memory Management in DuckDB* (2024), https://duckdb.org/2024/07/09/memory-management.html
* Zaharia et al., *Resilient Distributed Datasets*, NSDI 2012.
* Rocklin, *Dask: Parallel Computation with Blocked Algorithms and Task Scheduling*, SciPy 2015.
* Python docs, `PYTHONHASHSEED` / hash randomization (CPython ≥ 3.3).
