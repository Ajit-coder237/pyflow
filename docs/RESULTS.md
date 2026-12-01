# Measured results

**Hardware / software:** sandbox VM, **1 vCPU**, 4 GB RAM, Linux, Python 3.12.3,
pandas 3.0.6, DuckDB 2.0.1. Data: synthetic CSV, 1,000,000 rows × 9 columns (76 MB)
unless stated. Each case runs in a fresh subprocess; medians of 3 (E4: 1 run). Peak
memory = max summed RSS over the driver *and all worker processes*, sampled every 10 ms.

> **The one-core caveat matters.** Parallel speed-up cannot be shown on this machine,
> and with 2 workers on 1 core tasks time-slice each other. So per-task figures use
> *thread CPU time*, and "longest task" is the critical path a machine with enough
> cores would see. It is a model of parallel runtime, **not** a measured wall-clock
> speed-up. Re-run `benchmarks/bench_suite.py` on a multi-core machine to measure that.

## E1 — Against pandas and DuckDB (time / peak RSS)

| case | PyFlow, 1 thread | PyFlow, 2 processes | pandas | DuckDB |
|---|---|---|---|---|
| scan + count | 0.91 s / 54 MB | 1.17 s / 135 MB | 0.99 s / 250 MB | 0.20 s / 130 MB |
| filter + count | 1.12 s / 55 MB | 1.34 s / 147 MB | 0.84 s / 250 MB | 0.18 s / 131 MB |
| group-by mean (20 groups) | 1.46 s / 63 MB | 1.65 s / 154 MB | 1.02 s / 250 MB | 0.29 s / 134 MB |
| group-by, 1M distinct keys | 6.91 s / 447 MB | 6.18 s / 290 MB | 1.59 s / 246 MB | 0.29 s / 164 MB |
| join + group-by | 2.90 s / 167 MB | 2.76 s / 169 MB | 1.11 s / 250 MB | 0.26 s / 136 MB |

**Honest reading.** PyFlow is 1.0–1.7× pandas on simple scans/aggregations, ~4× on
high-cardinality group-by, ~2.5× on joins, and 5–25× DuckDB. It uses the *least memory*
on streaming queries (54–63 MB vs ~250 MB, because it never loads the file), but *more*
on high-cardinality aggregation (Python objects are large). It is not a faster engine
than pandas/DuckDB on one machine; its value is the mechanisms (adaptive shuffle, spill,
fault tolerance) and readability. Spark was **not** benchmarked (not available here), so
the "lighter than a JVM engine" hypothesis in the paper remains untested.

## E2 — Adaptive partition coalescing (tiny group-by, 2 worker processes)

| mode | reduce tasks | query time |
|---|---|---|
| static, 64 partitions | 64 | 15 ms |
| static, 200 partitions (Spark's default) | 200 | 42 ms |
| **adaptive** | **1** | **4 ms** |

## E3 — Skew join (80 % of 1M left rows share one key; 2 workers)

| mode | reduce tasks | skew splits | longest task (CPU) | total task CPU | longest / total | wall (1 core) |
|---|---|---|---|---|---|---|
| static | 16 | 0 | 0.23 s | 0.29 s | 80 % | 1.32 s |
| **adaptive** | 4 | 1 | **0.11 s** | 0.28 s | **40 %** | 1.39 s |

Skew splitting halves the critical path of the reduce stage with no extra total work.
On one core the wall time is unchanged (within 5 %), as expected: the gain needs ≥ 2 cores.
The remaining 40 % is the unsplit pieces; a hot key inside one map block cannot be divided.

## E4 — Memory budget (group-by, 1M distinct keys, 2 worker processes)

| mode | peak RSS (driver + workers) | time |
|---|---|---|
| unbounded | 250 MB | 6.4 s |
| budget 128 MB | 243 MB | 6.0 s |
| budget 64 MB | 215 MB | 7.4 s |
| budget 32 MB | 142 MB | 7.6 s |
| budget 16 MB | **120 MB** | 6.9 s |

Memory falls by ~52 % at the tightest budget for ~8 % more time. The 128 MB row is flat
because the natural working set per worker (~64 MB) is already under it. RSS cannot fall
below the interpreter baseline of the driver plus workers (~100 MB here), so the budget
is a *soft target*, not a cap. In-process `tracemalloc` measurement (thread mode, 40k
rows, `tests/test_spill.py`) shows the engine's own working set falling ~20× (21 MB → 1 MB).

## E5 — Column pruning (group-by using 2 of 9 columns, 1 thread)

| mode | time | peak RSS |
|---|---|---|
| off | 2.54 s | 85 MB |
| **on** | **1.47 s** | **63 MB** |

## E6 — Fault recovery (90 × 50 ms tasks)

| scenario | time |
|---|---|
| 3 TCP workers, healthy | 0.81 s |
| 3 TCP workers, one killed mid-run | 1.06 s (all 90 tasks completed) |
| process pool, healthy | 2.32 s |
| process pool, one worker process killed | 2.47 s (pool rebuilt once, all tasks completed) |

## Engine-level before/after (identical data, 300k rows, 1 thread)

| | original v0.1 | v0.2 |
|---|---|---|
| filter + group-by mean | 2.30 s | **0.51 s** |
| join + group-by | 4.82 s | **0.77 s** |
| peak RSS | 261 MB | **85 MB** |

Two optimisations found during benchmarking account for much of E1 (same engine,
before → after): pausing the cyclic GC inside tasks (1M-key group-by, 1 thread:
21.8 s → 6.4 s) and pruning columns through joins (join + group-by: 8.97 s → 2.90 s,
562 MB → 167 MB).

---

## v0.3 Multi-Core Evaluation (8 CPUs, Windows, Python 3.13.5, 300k rows)

Measured on an 8-core machine (`benchmarks/results/v3_multicore.json`, 300k synthetic rows,
`reps=1`, process workers):

### E6 (v0.3) — Multi-core parallel scaling

| case | workers | wall time | speedup | peak RSS |
|---|---|---|---|---|
| `groupby_highcard` | 1 | 70.41 s | 1.00× | 128 MB |
| `groupby_highcard` | 2 | 38.29 s | **1.84×** | 156 MB |
| `groupby_highcard` | 4 | **20.27 s** | **3.47×** | 251 MB |
| `groupby_highcard` | 8 | 21.16 s | 3.33× | 426 MB |
| `skew_join` | 1 | 18.04 s | 1.00× | 74 MB |
| `skew_join` | 2 | 4.52 s | **3.99×** | 110 MB |
| `skew_join` | 4 | **4.09 s** | **4.41×** | 160 MB |
| `skew_join` | 8 | 4.31 s | 4.18× | 203 MB |

Process-based parallelism scales up to **3.47×** on 4 workers for high-cardinality
group-by and **4.41×** on 4 workers for skewed join before IPC/pickle serialization and
8-thread contention flatten scaling at 8 workers.

### E7 (v0.3) — Top-N fusion & v0.3 mechanisms (4 process workers)

| experiment | mode | wall time | peak RSS |
|---|---|---|---|
| `sort` vs `topn` | full external sort | 5.49 s | 284 MB |
| `sort` vs `topn` | **Top-N bounded heap (`limit 20`)** | **1.75 s** | **258 MB** |
| `join_filter` | predicate pushdown off | 5.50 s | 255 MB |
| `join_filter` | predicate pushdown on | 6.01 s | **238 MB** |

Fusing `sort().limit(20)` into a bounded-heap `TopN` cuts wall time by **3.14×**
(5.49 s → 1.75 s) and reduces peak RSS (284 MB → 258 MB). Predicate pushdown lowers
peak RSS on `join_filter` (255 MB → 238 MB) by filtering before the shuffle.

## E8 — Preflight memory calibration (Windows, Python 3.13.5, 50k rows)

`python benchmarks/calibrate_preflight.py` compared the sampled estimator against a full
thread-mode `DataFrame.collect()` measured with `tracemalloc`. The run used 8 logical CPUs,
but configured one in-process worker. Estimates were stable across 1%, 2%, and 5% samples:
the 12-shape calibration test passed its criteria of at least 11/12 actual peaks inside the
reported range, at least 10/12 point estimates within 2× of actual, all estimates within
35% across sample fractions, and no false `OPTIMAL` verdicts. With the final 1.04 calibration
factor, the matrix achieved 12/12 range coverage, 12/12 point estimates within 2×, stable
estimates for all 12 shapes, and zero false `OPTIMAL` verdicts. The factor is the rounded
reciprocal of the median point-estimate ratio on this original matrix; hold-out workloads were
not used to select it.

| plan shape | estimate / actual at 2% |
|---|---:|
| scan | 0.95× |
| filter | 0.94× |
| project | 1.08× |
| low-cardinality group-by | 1.94× |
| high-cardinality group-by | 0.52× |
| broadcast join | 0.93× |
| shuffle join | 0.92× |
| sort | 0.93× |
| Top-N | 1.53× |
| distinct | 1.53× |
| filter → join → group-by | 1.23× |
| skewed join | 1.05× |

These are analytical estimates of Python heap peaks for the local backend, not process RSS
or a memory cap. Workload shape still matters: high-cardinality group-by is the least
accurate point estimate in this matrix, and users should treat the reported interval as the more
conservative sizing signal. `DataFrame.preflight(stats=True)` additionally performs a full
cardinality pass for group-by keys.

## E9 — Kaggle replay reference

The replay regression in `tests/test_preflight_replay.py` generates 200,000 orders with exactly
129,376 rows on `user_id=1` (64.688%), a 5,000-row users/regions table, an outer join, region
aggregation, sort/limit, and a UDF containing a `pandas` import. It checks sizing at 8 MB and
64 MiB budgets, estimate stability at 1%, 2%, and 5% samples, the recommended budget against
measured heap, and sorted row equality with optimizer rewrites enabled and disabled.

The following before/after numbers are the Kaggle run reported by the project author; they are
reference measurements, not measurements from this Windows calibration session:

| plan | median wall time | median Python heap peak |
|---|---:|---:|
| baseline | 3.818 s | 14,721,310 B |
| optimized | 2.070 s | 4,469,976 B |
| change | **1.85× faster** | **69.6% lower** |

Telemetry attributed the change to a shuffle join and full sort in the baseline versus a
broadcast join and Top-N in the optimized plan; neither run spilled, and both used one worker.

## E10 — Independent hold-out calibration

The first frozen-model attempt failed its thresholds: range coverage was 3/5 (need 5/5),
point estimates within 2× were 2/5 (need 4/5), sample stability was 3/5 (need 5/5), and
there were zero false `OPTIMAL` verdicts. Its process-mode case compared a worker-aware
estimate with driver-only `tracemalloc`, so the process measurement was corrected to aggregate
process-tree RSS delta. The 1.04 correction above was then selected only from the original
12-shape matrix; no hold-out values were used to tune estimator constants.

The one permitted post-retuning hold-out run used model 0.3.2 and still missed the targets:
range coverage 4/5 (need 5/5), point estimates within 2× 3/5 (need 4/5), stability 4/5
(need 5/5), and zero false `OPTIMAL` verdicts. No further tuning was done against these
hold-out results.

| hold-out shape | estimate (MB) | range (MB) | actual (MB) | estimate / actual |
|---|---:|---:|---:|---:|
| wide strings, chunk 256 (heap) | 15.45 | 6.19–38.53 | 19.94 | 0.77× |
| Zipf s=1.1, chunk 2048 (heap) | 2.86 | 1.15–7.13 | 1.81 | 1.57× |
| Zipf s=1.1, chunk 10000 (heap) | 9.83 | 3.81–25.39 | 3.90 | 2.52× |
| Zipf s=1.1, chunk 16384 (heap) | 16.11 | 6.24–41.60 | 5.68 | 2.84× |
| Zipf s=1.1, 2 process workers (RSS delta) | 52.00 | 50.29–56.27 | 52.24 | 1.00× |

These are disclosed calibration failures, not performance or sizing guarantees. In particular,
larger chunks and Zipf-skewed aggregation remain areas where this analytical model needs
improvement; the hold-out dataset remains untouched for any future calibration work.
