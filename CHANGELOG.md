# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may include breaking changes).

## [Unreleased]

### Added
- Open-source project scaffolding: MIT license, contributing guide, code of conduct, security
  policy, issue and pull-request templates, CI and release workflows.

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
