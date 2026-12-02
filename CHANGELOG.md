# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may include breaking changes).

## [Unreleased]

### Added
- Opt-in preflight execution gate on Executor.eval()/count(): deterministic schema/source
  blockers, sampled memory-budget decisions, explicit PreflightBlockedError reports, and
  source/config fingerprinting so cached approvals are invalidated when inputs change.
- AI auditor prompts now include deterministic blocking issues and rules-based configuration
  recommendations; the model is explicitly instructed not to override execution blockers.
- Experimental PyFlow MLlib 0.1: pure-Python CART and RandomForestClassifier, deterministic
  train/test splitting, scheduler-backed independent tree training, predictions, classification
  metrics, feature importance, and a minimal Pipeline API. Preflight also estimates retained
  trees and concurrent worker workspaces before full data collection when feature columns are explicit.
- Streamlit demo workflows for preflight enforcement, optional AI auditing, and a live
  process-worker Random Forest experiment; see docs/MLLIB.md for current boundaries.
- Plain-language technical guide covering the public API, execution flow, module map,
  measured progress, and known limitations.
- Preflight memory sizing now reports calibrated low/high peak estimates, dominant stage
  components, and a distinct `UNCERTAIN` verdict when the budget overlaps the estimate.
- Outer-join sizing handles a fully sampled small dimension without scaling its unmatched
  sample rows with the sampled fact side; estimate confidence now reflects range width.
- `DataFrame.stats()` offers exact or HyperLogLog distinct counts, and sampled preflight
  can request a full-plan cardinality pass with `stats=True`.
- `benchmarks/calibrate_preflight.py` compares sampled predictions with full thread-mode
  collection peaks across representative plan shapes and sample fractions, and supports a
  frozen `--holdout` matrix for wide strings, Zipf keys, chunk sizes, and process mode.
- Open-source project scaffolding: MIT license, contributing guide, code of conduct, security
  policy, issue and pull-request templates, CI and release workflows.

## [0.3.0]

### Added
- **Logical Query Optimizer** (`pyflow/optimizer.py`): predicate pushdown below projects, joins
  (with outer-join NULL safety), grouping keys, sorts, and distinct operations; Top-N fusion
  (`Limit(Sort) -> TopN`); and redundant project folding.
- **Adaptive Broadcast Hash Join**: uses `broadcast_threshold_bytes` to stream the probe side
  without shuffling when the build side fits within the threshold.
- **Complete Relational Operators**: right and outer joins, spillable `distinct()` /
  `drop_duplicates()`, budgeted external merge `sort()` / `sort_values()`, and bounded-heap Top-N.
- **Intra-Block Skew Splitting**: `split_block_chunks` splits single-block skewed partitions at
  chunk granularity.
- **8-Core Benchmarks**: multi-core scaling and v0.3 mechanism benchmarks in
  `benchmarks/bench_suite.py` and `docs/RESULTS.md`.
- **Config Validation**: `PyFlowConfig._validate()` rejects invalid worker counts, chunk sizes,
  and thresholds.

### Fixed
- Windows `time.thread_time()` 15.6 ms tick granularity could cause `ZeroDivisionError` in
  `test_skew_split_reduces_critical_path`; task wall-time statistics now cover fast tasks.

## [0.2.0]

### Added
- Adaptive shuffle planning: partition coalescing and skew-join splitting from measured sizes.
- Budgeted spilling (Grace-style partitioning) for map output, reducers and task results.
- Fused streaming narrow operations; parallel byte-range CSV scan; column pruning; `explain()`.
- Process-stable shuffle hash.
- Crash recovery for local process pools; dead-worker recovery and HMAC-authenticated frames
  for TCP workers.
- Named and multi-aggregations, global `agg()`, `count("*")`, NULL-aware aggregates.

### Changed
- `limit(n)` is now global and ordered, and stops scanning early.
- NULL join keys never match (SQL semantics).
- Settings belong to the engine (`Executor(config=...)`) or `set_config(...)`.

### Fixed
- Lambda filters now work with process pools (predicates recompile on the worker).
- `pip install -e .` packaging for the `pyflow` package.
- `read_csv` argument name no longer shadows the `config` module.
- Shuffle no longer raises `KeyError` on empty chunks.
- `memory_budget_bytes` is enforced rather than ignored.
- See [docs/VALIDATION.md](docs/VALIDATION.md) for the full list of defects found by tests.

## [0.1.0]

- Initial prototype.
