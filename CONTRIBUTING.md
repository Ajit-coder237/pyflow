# Contributing to PyFlow

Thank you for helping improve PyFlow. Bug reports, tests, documentation, benchmarks, and code
contributions are welcome. For substantial changes, open an issue first to discuss the approach.

## Development setup

PyFlow requires Python 3.10 or newer. From your fork or clone, create and activate a virtual
environment, then install the development tools.

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the test suite and lint checks from the repository root:

```bash
python -m pytest
ruff check .
```

## Benchmarks

Install the optional benchmark dependencies and generate a local dataset:

```bash
python -m pip install -e ".[bench]"
python benchmarks/gen_data.py --rows 1000000 --out-dir data
python benchmarks/bench_suite.py --data data --reps 3 --experiments all
python benchmarks/bench_fault.py
```

The benchmark suite writes JSON results under `benchmarks/results/` by default. Include the
hardware, operating system, Python version, data size, and exact command when sharing results.
See [docs/RESULTS.md](docs/RESULTS.md) for existing measurements and caveats.

## Architecture map

- `pyflow/dataframe.py`: public lazy DataFrame API; builds logical plans.
- `pyflow/plan.py`: logical plan node definitions.
- `pyflow/optimizer.py`: logical rewrites such as predicate pushdown and Top-N fusion.
- `pyflow/executor.py`: plans and schedules stages, adaptive shuffles, and joins.
- `pyflow/tasks.py`: picklable worker-side scan, map, shuffle, and reduce operations.
- `pyflow/config.py`, `pyflow/scheduler.py`, and `pyflow/distributed.py`: execution settings and
  local/remote scheduling.

## Fork, branch, and pull request

1. Fork `Ajit-coder237/pyflow` on GitHub and clone your fork.
2. Create a focused branch from `main`, for example:
   `git switch -c fix/short-description` or `git switch -c feat/short-description`.
3. Make the change, add or update tests, and update relevant documentation.
4. Run `python -m pytest` and `ruff check .` locally.
5. Commit and push your branch to your fork, then open a pull request against `main`.
6. Fill in the pull-request template and respond to review feedback.

## Contribution guidelines

- Keep runtime dependencies in `pyflow/` limited to the Python standard library. Optional
  dependencies belong in development or benchmark extras.
- Worker tasks and predicates must be picklable and module-level, including for Windows
  process-spawn mode.
- Use `pyflow/hashing.py`, not Python's randomized built-in `hash()`, for shuffle partitioning.
- Preserve SQL-like NULL behavior: NULL join keys do not match and aggregates ignore NULLs.
- Add regression tests for bug fixes and edge cases for new operators.
- Keep performance claims reproducible and report the hardware, Python version, dataset size,
  exact command, and relevant limitations.

## Code of Conduct

Participation is subject to the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
