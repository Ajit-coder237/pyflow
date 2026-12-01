<div align="center">

# PyFlow

**PyFlow 0.3: an adaptive, memory-aware data-processing engine in pure Python — zero runtime dependencies.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![CI](https://github.com/Ajit-coder237/pyflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Ajit-coder237/pyflow/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-beta-blue)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

</div>

PyFlow is a lazy DataFrame API on top of a real execution engine, small enough to read in
an afternoon. It exists to explore *how* engines like Spark and DuckDB handle shuffle, skew,
spilling and failures, and to make those mechanisms easy to study, test and extend.

> **Honest positioning.** PyFlow is **not** faster than pandas or DuckDB on one machine
> (about 1–4x slower than pandas, 5–25x slower than DuckDB in our measurements). Its value is
> the mechanisms and their measured trade-offs, plus a codebase you can actually read.
> See [docs/RESULTS.md](docs/RESULTS.md) for every number and caveat.

## Quick start

Requires Python 3.10 or newer. From the repository root, create a virtual environment,
activate it (`.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on
macOS/Linux), then install the development dependencies:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
pytest
```

Example (replace the input paths with your CSV files):

```python
from pyflow import DataFrame

employees = DataFrame.read_csv("data/employees.csv")
departments = DataFrame.read_csv("data/departments.csv")
top = (
    employees.join(departments, on="department")
    .filter(employees["age"] > 25)
    .groupby("department")
    .agg(avg_pay=("salary", "mean"))
    .sort("avg_pay", ascending=False)
    .limit(5)
)
top.show()
```

New here? Read the [contributor guide](CONTRIBUTING.md). Good first contributions include
cross-platform testing, focused bug fixes, and reproducible benchmark reports.

## Roadmap

- Add multi-machine benchmarks and compare with Spark or Dask.
- Improve macOS coverage for process and TCP schedulers.
- Explore window operators, Parquet input, and shared-storage shuffle.

## Table of contents

- [Features](#features)
- [PyFlow MLlib](#pyflow-mllib-experimental)
- [Preflight execution gate](#preflight-execution-gate)
- [Quick start](#quick-start)
- [Usage](#usage)
- [How it works](#how-it-works)
- [What changed from v0.1](#what-changed-from-v01-and-why)
- [Configuration](#configuration-pyflowconfig)
- [Distributed mode](#distributed-mode)
- [Benchmarks and results](#benchmarks-and-results)
- [Project layout](#project-layout)
- [Limitations](#limitations-read-these)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)

## Features

- **Lazy DataFrame API**: `filter`, `select`, `map`, `with_column`, `join` (inner/left/right/outer), `groupby().agg()`, `sort()`, `distinct()`, `limit`, `repartition`, `explain()`, `preflight()`, `to_pandas()`.
- **Preflight advisor**: inspects the optimized DAG and UDF source statically, with optional bounded sampling for memory sizing.
- **Preflight execution gate**: can block full jobs on invalid schemas, inaccessible sources, and insufficient or uncertain resource estimates.
- **Experimental PyFlow MLlib**: native CART and Random Forest classification, with independent tree-training tasks dispatched through the PyFlow scheduler.
- **Fused streaming pipelines**: narrow operations run chunk by chunk on workers.
- **Parallel CSV scan**: byte-range splits with file-wide type inference.
- **Column pruning**: only the columns a query needs are parsed, including through joins.
- **Logical query optimizer**: predicate pushdown, project folding, and `sort().limit(n)` fusion into bounded-heap Top-N.
- **Adaptive shuffle**: partitions are coalesced and skewed join partitions are split, driven by
  *measured* bucket sizes (the idea behind Spark's adaptive query execution).
- **Adaptive broadcast hash join**: small join sides can be broadcast without shuffling the probe side.
- **Budgeted spilling**: Grace-style hash partitioning and external merge sort under a memory budget.
- **Schedulers**: thread pool, process pool, or TCP workers, with retries and crash recovery.
- **SQL NULL semantics** in joins and aggregates.
- **Well tested**: 241 tests, including randomized comparison against reference
  implementations and fault injection ([docs/VALIDATION.md](docs/VALIDATION.md)).

## Usage

```python
from pyflow import DataFrame, set_config

set_config(n_workers=4, memory_budget_bytes=512 << 20)

df = DataFrame.read_csv("data/employees.csv")
dept = DataFrame.read_csv("data/dept.csv")

(
    df.join(dept, on="department", how="inner")  # auto-broadcasts small join sides
    .filter(df["age"] > 25)  # pushed below Join by the optimizer
    .groupby("department")
    .agg(avg_pay=("salary", "mean"), n=("*", "count"))
    .sort("avg_pay", ascending=False)
    .limit(5)  # fused into bounded-heap Top-N
    .show()
)

df.join(dept, on="department").filter(df["age"] > 25).explain()
```

## Preflight advisor

`preflight()` reports execution barriers, static schema issues, and risky callable code without
executing tasks. Pass a positive `sample_fraction` to execute a deterministic micro-sample in a
temporary directory and estimate peak memory with a range and dominant component. Use
`stats=True` to scan full-plan grouping keys for exact cardinality when a more reliable estimate
is worth the additional I/O. Configure optional JSONL execution telemetry with
`PyFlowConfig(telemetry_path="runs.jsonl")`; sampled preflight runs never write telemetry.
For sampled reports, range confidence is `1 / (1 + log2(high / low))`; narrower estimate ranges
therefore yield higher confidence. Static-only reports do not claim a range confidence.
For a local Hugging Face review of the findings and UDF source, install `pip install "pyflow[ai]"`.
The first audit may download the configured model if it is not already cached.

```python
report = df.preflight(sample_fraction=0.01, ai_audit=True)
print(report.summary())
```

`DataFrame.stats(columns, approx=True)` returns approximate distinct counts by default. Run
`python benchmarks/calibrate_preflight.py` to compare sampled estimates with full thread-mode
collection peaks on the local machine. After freezing estimator changes, run
`python benchmarks/calibrate_preflight.py --holdout` once to evaluate independent wide-string,
Zipf-skew, chunk-size, and process-mode workloads.

## PyFlow MLlib (experimental)

PyFlow MLlib 0.1 provides a native Random Forest classifier without a scikit-learn or
NumPy runtime dependency. It supports CART/Gini trees, bootstrap sampling, random feature
subsets, scheduler-backed tree training, prediction, classification metrics, and feature
importance. The first release collects the training DataFrame on the driver and parallelizes
independent tree fitting; it is not yet partitioned or out-of-core model training.

See [docs/MLLIB.md](docs/MLLIB.md) for the API, example, test coverage, and limitations.

~~~python
from pyflow import DataFrame, Executor, PyFlowConfig
from pyflow.ml import Pipeline, RandomForestClassifier

config = PyFlowConfig(
    n_workers=4,
    use_processes=True,
    memory_budget_bytes=256 << 20,
    preflight_enabled=True,
)
data = DataFrame.read_csv("training.csv")
pipeline = Pipeline(stages=[
    RandomForestClassifier(n_estimators=24, max_depth=8, seed=42)
])
with Executor(config=config) as engine:
    model = pipeline.fit(
        data, label_col="target", feature_cols=["feature_a", "feature_b"],
        engine=engine, test_size=0.2,
    )
    print(model.evaluate())
    predictions = model.transform(data, engine=engine)
~~~

## Preflight execution gate

The gate is opt-in for backward compatibility. Enable it on the PyFlowConfig passed to
an Executor. Executor.eval() and Executor.count() run preflight before submitting the full
job. Known schema/source errors and resource-policy failures raise PreflightBlockedError,
which exposes both the report and its blocking reasons. For Random Forest pipelines, explicit feature columns also enable a heuristic estimate
of retained trees and concurrent worker workspaces before the full data collection. The AI
auditor is explanatory only: it does not decide whether a job is allowed to execute.

See the live demo and configuration reference for the full policy.

## How it works

1. **Plan**: a lazy logical plan is built; the optimizer prunes unused columns, pushes predicates
   toward their inputs, folds redundant projections, and fuses sort-plus-limit into Top-N.
2. **Scan and map**: CSV byte ranges are scanned in parallel; narrow ops are fused into one
   streaming task per range. Shuffle stages hash rows into many fine-grained buckets using a
   process-stable hash (Python's built-in `hash()` of strings differs per process).
3. **Adaptive planning**: measured bucket sizes decide how many reduce tasks to run: small
   buckets are coalesced, skewed join buckets are split, and small join inputs can be broadcast.
4. **Reduce**: reducers merge buckets in parallel; when a memory budget is set, map output,
   reducers and results spill to disk through Grace-style partitioning.
5. **Fault tolerance**: lost worker processes are replaced and their tasks re-run; a dead
   TCP worker's tasks are re-queued on other workers.

New to the code? Start with the [plain-language technical guide](docs/TECHNICAL_GUIDE.md).
For a deeper execution-model reference, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What changed from v0.1 (and why)

| Area | v0.1 | v0.3 |
|---|---|---|
| Narrow ops | one stage each; data bounced through the driver | fused, streaming, run on workers |
| CSV scan | sequential in the driver | parallel byte ranges, file-wide type inference |
| Shuffle hash | `hash()` in driver | process-stable hash (required once workers hash) |
| Reduce side | merged in the driver | parallel reduce tasks on workers |
| Partitioning | fixed `num_partitions` | **adaptive**: coalesce from measured sizes, split skewed joins |
| Memory | `memory_budget_bytes` unused | **enforced**: map/reduce/outputs spill to disk |
| `limit(n)` | per-partition (wrong) | global, ordered, stops scanning early |
| Joins | NULL keys matched | SQL semantics; inner/left/right/outer joins; adaptive broadcast hash join |
| Aggregates | one per column | named / multi-agg, global `agg()`, `count('*')`, NULL-aware |
| Sort & distinct | none | budgeted external merge sort, bounded-heap Top-N, hash-spilled `distinct()` |
| Optimizer | none | predicate pushdown, Top-N fusion, project folding, column pruning; `explain()` |
| Remote | round-robin, any failure = retry same batch | pull-based queue, dead-worker recovery, HMAC auth, handshake |
| Local pool | crashed worker = job dies | pool rebuilt, lost tasks re-run |
| Tests | 7 | 162 (randomized vs reference, fault injection, process mode, v0.3 optimizer/sort/broadcast) |

## Configuration (`PyFlowConfig`)

| Field | Default | Meaning |
|---|---|---|
| `n_workers`, `use_processes` | cpu-1, True | pool size; processes = real parallelism |
| `chunk_size` | 50 000 | rows per chunk (streaming unit) |
| `scan_split_bytes` | auto | CSV byte-range size (4–64 MB auto) |
| `adaptive` | True | coalescing + skew handling; False = static `num_partitions` |
| `initial_buckets` | 64 | fine-grained shuffle buckets before coalescing |
| `target_partition_bytes` / `min_partition_bytes` | 64 MB / 1 MB | AQE-style advisory size |
| `skew_factor` / `skew_min_bytes` | 3.0 / 8 MB | skew rule |
| `broadcast_threshold_bytes` | 8 MB | auto-broadcast small join sides; `0` disables |
| `predicate_pushdown` | True | push eligible filters below joins, projects, and group-by keys |
| `memory_budget_bytes` | None | total spill budget across workers |
| `preflight_enabled` | False | run preflight before eval/count |
| `preflight_sample_fraction` | 0.02 | bounded sample fraction; 0 = static-only |
| `preflight_block_on_uncertain` | True | block uncertain memory estimates |
| `preflight_require_sizing` | True | block if resource sizing cannot complete |
| `column_pruning` | True | parse only needed columns |

Settings belong to the **engine** (`Executor(config=...)`) or to `set_config(...)` for
the shared default engine; plans don't capture them.

## Distributed mode

```bash
python -m pyflow.distributed --port 9001 --procs 2 --token s3cret    # on each machine
```
```python
from pyflow import Executor, RemoteScheduler, PyFlowConfig, DataFrame

sched = RemoteScheduler([("10.0.0.5", 9001), ("10.0.0.6", 9001)], token="s3cret")
with Executor(scheduler=sched, config=PyFlowConfig(chunk_size=50_000)) as eng:
    df = DataFrame.read_csv("/shared/employees.csv")  # path must be readable by workers
    df.groupby("department").agg(n=("*", "count")).show(engine=eng)
```
**Security:** tasks are pickled; unpickling runs code. Use only on trusted networks.
See `docs/ARCHITECTURE.md`. Remote mode has no shared filesystem, so shuffle data goes
through the driver and memory-budget spilling is off.

## Benchmarks and results

```bash
pip install -e ".[bench]"
python benchmarks/gen_data.py --rows 1000000 --out-dir data
python benchmarks/bench_suite.py --data data --reps 3 --experiments all
python benchmarks/bench_fault.py
```

Measured results, hardware, and caveats are in [docs/RESULTS.md](docs/RESULTS.md). On the
8-CPU Windows benchmark machine, the 300k-row `groupby_highcard` case reached 3.47× speedup
with four workers, and `skew_join` reached 4.41×. Fusing `sort().limit(20)` reduced measured
wall time from 5.49 s to 1.75 s. These results are workload- and machine-specific; the full
measurements and limitations are documented alongside the [benchmark results](docs/RESULTS.md).
A research write-up draft lives in [paper/PAPER.md](paper/PAPER.md).

## Project layout

```
pyflow/          engine: dataframe.py (API), plan.py, optimizer.py, executor.py, tasks.py,
                 scheduler.py, distributed.py, io.py, predicate.py, aggregations.py, hashing.py,
                 config.py, preflight.py, ai_auditor.py, ml/ (CART, Random Forest, pipeline)
tests/           pytest suite (correctness, adaptive, spill, fault, process mode, API)
benchmarks/      data generator and benchmark harness, plus recorded results
docs/            ARCHITECTURE.md, MLLIB.md, RESULTS.md, VALIDATION.md
paper/           research write-up draft
run_demo.py      runnable end-to-end example
```

## Limitations (read these)

Pure-Python row processing is far slower than DuckDB/pandas on one machine; CSV only; no window
functions; output order is unspecified except after `sort()`; the memory budget is a soft target
(the interpreter baseline sets a floor); remote mode is trust-based and was tested on loopback
only. Full list in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Contributing

Contributions of all sizes are welcome: bug reports, tests, docs, benchmarks, features.
Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md)
first. Look for issues labelled `good first issue`.

## Security

Distributed mode unpickles tasks, which executes code. Never expose workers to untrusted
networks. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE) © PyFlow contributors
