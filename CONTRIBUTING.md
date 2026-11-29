# Contributing to PyFlow

Thanks for your interest! PyFlow is a small, readable engine, and we want to keep it that
way. Bug reports, tests, docs, benchmarks and features are all welcome.

## Ways to help

- **Run the benchmarks on a multi-core machine** and share the output (the most valuable
  contribution right now; see [docs/RESULTS.md](docs/RESULTS.md) for the caveat).
- Pick an item from the roadmap in the [README](README.md#roadmap) or an issue labelled
  `good first issue` / `help wanted`.
- Add tests for edge cases, or fix a bug you hit.
- Improve documentation.

For anything larger than a small fix, **open an issue first** so we can agree on the approach
before you spend time on it.

## Development setup

```bash
git clone https://github.com/Ajit-coder237/pyflow.git
cd pyflow
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest          # all tests must pass (~10 s)
ruff check .    # lint must be clean
```

Benchmarks additionally need `pip install -e ".[bench]"`.

## Workflow

1. Fork the repo and create a branch from `main` (`fix/short-description`, `feat/short-description`).
2. Make your change in small, focused commits.
3. Add or update tests. Every bug fix needs a regression test; every feature needs tests for
   its behaviour and its edge cases (NULLs, empty inputs, skew, worker failure where relevant).
4. Run `pytest` and `ruff check .` locally.
5. Update docs (`README.md`, `docs/`) and `CHANGELOG.md` (under "Unreleased") if behaviour changes.
6. Open a pull request using the template. CI must be green before review.

## Code guidelines

- **Zero runtime dependencies.** The engine uses only the standard library. Optional tools
  (pandas, DuckDB, psutil) may be used in `benchmarks/` and tests only.
- Tasks sent to workers must be **picklable and module-level** (see `pyflow/tasks.py`).
  Do not capture lambdas or compiled code objects in plans.
- Never use Python's built-in `hash()` for shuffle partitioning. It is randomised per process;
  use `pyflow/hashing.py`.
- Keep NULL semantics SQL-like: NULL join keys never match; aggregates ignore NULLs.
- Prefer clarity over cleverness; this project doubles as a learning resource.
- Line length 100, type hints encouraged on public APIs.

## Performance claims

Any claim about speed or memory must come with a reproducible benchmark (script plus the
hardware, Python version and data size), and must report where PyFlow is slower as well as
faster. We would rather publish an honest negative result than an unverifiable win.

## Reporting bugs

Use the bug report template. A minimal reproducing script, your Python version and OS, and
the full traceback make a fix much faster.

## Code of Conduct

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
