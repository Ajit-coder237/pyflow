# PyFlow v0.3.1 → v0.8 — Implementation Plan for the Coding Agent

> **Audience:** an autonomous coding agent working in `Ajit-coder237/pyflow` (currently v0.3.0, `main` @ `434273e`).
> **How to use:** drop this file in `docs/PLAN.md`. Give the agent **one step at a time** (IDs like `S0.1`).
> Every step lists *Goal · Evidence · Files · Do · Tests · Acceptance · Pitfalls*. Do not start a step whose
> *Depends on* is unfinished.

---

## 0. Agent operating protocol (read first, applies to every step)

1. **One step = one branch = one PR.** Branch `feat/<step-id>-<slug>`. Update `CHANGELOG.md` in the same PR.
2. **Tests first.** Write the failing tests named in the step, then implement. A bug fix needs a test that fails without it.
3. **Gate before every commit:** `ruff check . && ruff format --check . && pytest -q` must be green on a clean checkout.
   Existing suite (188 tests) must stay green **unmodified** unless the step says to parametrize it.
4. **Zero runtime dependencies stays true.** `pyproject.toml` `dependencies = []`. New capabilities go behind *optional extras*
   (`arrow`, `ml`, `torch`, `ai`, `predict`, `bench`) and **every import of an optional package is lazy and guarded**,
   with a clear `ImportError` message. The pure-Python path must keep passing with the extra *not installed* (CI proves it).
5. **No silent semantic drift.** NULL handling, integer/float typing, ordering guarantees (none), join key semantics must be
   identical across backends. Where they differ, the step must say so and test it.
6. **No performance claim without a benchmark** in `benchmarks/` (fresh process, ≥3 runs, median, hardware noted).
   Report regressions. Never edit a benchmark threshold to make a test pass.
7. **LLMs explain; rules decide.** No model output may ever choose a config value, change a plan, or gate execution.
8. **Security:** never add `eval`, `pickle.loads` of untrusted data, or `shell=True`. Existing pickle paths stay documented as trusted-network-only.
9. If a step's *Evidence* assumption turns out false when you measure, **stop and report** instead of improvising.
10. Keep `engine.stats` and telemetry backward compatible (add fields, never rename).

**Repo facts you can rely on (verified):** `pyflow/` = `dataframe, plan, optimizer, executor (925 LOC), tasks (1087), preflight (669),
ai_auditor, scheduler, distributed, io, predicate, aggregations, hashing, chunk, config`. Plan nodes: `ScanCSV, Filter, Project, MapRows,
WithColumn, Limit, GroupByAggregate, Join, Repartition, Sort, TopN, Distinct`. `Chunk` = columnar **Python lists** (`dict[str, list]`).
`Chunk`/`.columns[...]` is touched at ~45 sites, concentrated in `tasks.py` → a backend seam is a bounded refactor.
Preflight lives in `preflight.py` (`analyze_plan_static`, `run_sample_preflight`); optional AI in `ai_auditor.py` (`pyflow[ai]`).

---

## 1. Measured ground truth (this is why the order below is what it is)

Measured in a sandbox (1 vCPU, Python 3.12.3, pyarrow 26.0.1). **Re-measure on your hardware before quoting.**

| Finding | Measurement |
|---|---|
| Preflight projection is unstable & inflated | Reconstructed scenario (200k orders, 80 % hot key, join+groupby). Projected peak: **102 MB @1 % sample, 53 MB @2 %, 53 MB @5 %, 52 MB @10 %** vs **actual 15.9 MB** (tracemalloc, full run). Estimate swings 2× with sample size and is 3–6× high. |
| Cause | `projected = max(tracemalloc_peak, deep, pickle_bytes) / sample_fraction`. (a) fixed executor/import/deepcopy overhead is multiplied by 1/f; (b) PyFlow is *streaming* — memory is bounded by chunk size, group count, build side — so linear-in-rows extrapolation is the wrong model; (c) `max()` mixes unrelated quantities (pickle size ≠ heap). |
| "6.5 KB/row" is not a real memory cost | Worst realistic Python layout (`list[dict]`, 3 numeric cols) = **192 B/row**. PyFlow's own columnar lists = **83 B/row** (numeric), **121 B/row** (2 string cols). A 6.5 KB/row figure is ~35× the worst real layout. |
| Arrow memory benefit | Freshly parsed 1 M × 3 numeric: PyFlow **79 MB** vs Arrow **23 MB** → **3.5×**. Strings: **115 MB vs 28 MB → 4.1×**. `list[dict]` 192 B/row vs Arrow 24 B/row → 8×. Low-cardinality string column dictionary-encoded: 3.8 MB vs 9.4 MB plain. |
| Arrow speed (1 M rows, same machine) | filter **13×**, group-by 5 groups **31×**, group-by 50 k groups **45×**, inner join 1 M×50 k **12×**, CSV parse **22×**. End-to-end will be lower (shuffle, IPC, scheduling — Amdahl). |
| Arrow cost | **167 MB** installed, import 0.14 s. IPC uncompressed 23 MB vs pickle 15 MB for 1 M×3 ints/floats (use LZ4/ZSTD IPC compression if wire size matters). |
| Parquet | 1 M×3: **11.1 MB vs CSV 17 MB**; single-column read 10 ms; `order_id < 100k` pushdown read 3.2 ms (row-group stats). |
| PyArrow API facts (v26) | **No public row-hash kernel** → deterministic bucketing must use the *dictionary trick* (`dictionary_encode` → hash only the dictionary values in Python with `stable_hash` → `pc.take`): verified identical to per-row Python, 4× faster. `Table.group_by(keys, use_threads=True)` accepts `use_threads=False`. No approximate-distinct kernel (only exact `count_distinct`). `select_k_unstable` exists (not `top_k_unstable`). `ParquetFileFragment.split_by_row_group(filter)` exists; row-group min/max available via `metadata.row_group(i).column(j).statistics`. |

---

## 2. Corrections to the external roadmap you were given

| Claim in that roadmap | Reality (evidence) | Consequence |
|---|---|---|
| "~250× smaller in columnar" | Measured **3.5–4×** vs PyFlow's *already columnar* lists; 8× vs `list[dict]` | Don't promise 250×. Arrow is still worth it for **speed** (12–45×). |
| "Python dict objects… each row is a hash table" | `Chunk` is columnar lists; dicts appear only in `collect()` / `map` / `with_column` UDF paths | The "1.3 GB" is an **estimator bug** (S0.1), not a data-layout fact. |
| "Switch auditor to `apply_chat_template`, `return_full_text=False`" | **Already done** (`ai_auditor.run_ai_audit` uses chat messages when the tokenizer has a template, `return_full_text=False`) | Remaining auditor work is caching, output validation, groundedness, fallback (S0.3). |
| "Dynamic partition coalescing (AQE-style)" as future work | **Exists since v0.2** for shuffle buckets (`plan_groups`, `coalesce_target`) | Only the *small-files-at-scan* gap remains (S7.4). |
| "20–100× faster" | Kernel-level 12–45×; end-to-end unknown | Decide only after benchmark E7 (S5.4). |
| "Arrow Flight removes arbitrary-code-execution risk" | Flight moves **data**; shipping **UDF code** still needs pickle/cloudpickle | Need expression DSL + UDF allow-list (S5.1, S8.1). Flight docs also flag the API as unstable and warn handshake tokens are insecure unless validated on **every** call. |
| "Speculate when 90 % done and >2× median" | Spark defaults: quantile 0.75, multiplier 1.5, min runtime 100 ms; LinkedIn found defaults wasteful at 10 K+ nodes and tuned to 0.90 / 4.0 / 30 s min. Speculation fixes slow *machines*, **not data skew**, and needs idempotent tasks | Conservative defaults + rate-based detection (S7.3). |
| "Train a predictor on 200–500 runs" | Many interacting dimensions (size, skew, workers, budget, query shape); sample-based estimators have worst-case unbounded error (Charikar et al.) | Analytical model first; learned model only if it beats it under leave-one-workload-out CV (S8.3). |
| `df.random_split(seed)` "via row hashes" | Right idea, but must hash a **stable key**, mixed with a strong 64-bit mixer. Spark's `randomSplit` is non-deterministic precisely because it depends on partition layout/sort order | S6.3. |

---

## 3. Architecture decisions (ADRs — don't relitigate without evidence)

- **ADR-1 Backend seam.** Introduce a `Batch` abstraction with `PythonBatch` (today's `Chunk`) and `ArrowBatch`. Default `backend="auto"` = Arrow if importable, else Python. Results must be equal across backends (set-equality, float `approx`).
- **ADR-2 Expression DSL is the foundation, not a nicety.** An immutable, JSON-serialisable expression AST (`pf.col`) is required for: Arrow kernels, Parquet predicate pushdown, column pruning, removing `eval`, and **pickle-free remote execution**. It precedes Arrow/Parquet.
- **ADR-3 Control plane vs data plane.** Control = small JSON task descriptors (no code). Data = Arrow IPC / Flight. UDFs referenced by `module:function` through an allow-list; pickled UDFs only behind `allow_pickle=True`.
- **ADR-4 Deterministic cross-process hashing** stays `pyflow.hashing.stable_hash`; Arrow bucketing uses the dictionary trick (§1). Never `hash()`, never a numpy hash with a per-process seed.
- **ADR-5 Rules decide, LLM explains.** `auto_config` and preflight are pure functions; the auditor only narrates computed facts.
- **ADR-6 Commit protocol for any file output** (checkpoints, quarantine, Parquet writes): write to a temp location, then publish atomically (dir rename on POSIX; **manifest-last** on object stores). Retries/speculation must be idempotent.
- **ADR-7 DuckDB is the test oracle** for relational semantics (it is already a bench dependency): joins, NULL ordering, group-by, windows.

---

## 4. Release map and dependency graph

```
S0.1 preflight model ─► S0.2 auto_config ─► S0.3 auditor polish
S0.4 telemetry schema ───────────────────────────────► S8.3 predictor
                       v0.3.1 (foundations)
S4.x validation + quarantine + preprocessing            v0.4   (pure Python, backend-independent)
S5.1 Expr DSL ─► S5.2 backend seam ─► S5.3 Arrow kernels ─► S5.4 benchmark E7 ─► S5.5 Parquet I/O     v0.5
S6.1 map_batches ─► S6.2 preprocessors ─► S6.3 random_split ─► S6.4 torch streaming (needs S7.1 checkpoint files)   v0.6
S7.1 checkpoint ─► S7.2 stage recovery ;  S7.3 speculation ; S7.4 small-file packing                  v0.7
S8.1 control/data plane + Flight ; S8.2 windows ; S8.3 predictor                                          v0.8
```
> Note vs the roadmap you received: validation (v0.4) ships **before** Arrow because it needs no new dependency and
> prevents the "15-hour failure" class immediately; the Expression DSL moves **earlier** (v0.5) because Arrow, Parquet pushdown and safe
> remote execution all depend on it. S6.4 needs checkpoint files, so S7.1 should land before S6.4 (develop S6.1–S6.3 first).

---

# PHASE v0.3.1 — Fix the foundations

## S0.1 — Rewrite the preflight memory model  *(highest priority)*

**Goal.** `estimated_peak_bytes` becomes a **range** whose centre is within 2× of reality, is stable across sample fractions, and never says OPTIMAL when the run would exceed the budget.

**Evidence.** §1 first two rows. Root cause = linear extrapolation of a whole-run peak that includes fixed overhead, in a streaming engine.

**Files.** `pyflow/preflight.py`, new `pyflow/stats.py`, `tests/test_preflight.py` (extend), new `tests/test_preflight_calibration.py`, new `benchmarks/calibrate_preflight.py`.

**Do.**
1. **Warm up, then measure increments.** Before sampling, run a trivial 10-row plan in the same process (imports, thread pool). For each sample execution use `tracemalloc.reset_peak()` and record `peak_increment = peak - current_at_start`. Remove the plan `deepcopy`, temp-dir setup and `Executor()` construction from the measured window.
2. **Two nested samples** (default fractions `f` and `2f`, e.g. 1 % and 2 %; deterministic stride sampling already exists in `_sample_csv`). Fit `bytes_per_row` from the **slope** `(P2−P1)/(rows2−rows1)` and treat the intercept as fixed overhead (discard it). If slope ≤ 0 or samples < 500 rows, fall back to `P2/rows2` and add a low-confidence warning.
3. **Component model** (per worker, replace `max(...)/fraction`). Compute each component from the plan stages that exist:
   - *Pipeline working set* = `min(chunk_size, rows_per_partition) × bytes_per_row_out × 2` (input chunk + output chunk).
   - *Aggregation state* = `NDV_per_task × entry_bytes`, with `entry_bytes = 200 + 45·n_keys + 105·n_aggs` (calibrated constants already in `tasks.py` — import them, don't duplicate). `NDV_per_task = min(NDV_total, rows_per_partition)`; reduce side `= NDV_total / n_reduce_partitions`.
   - *Hash-join build side* = exact right-side row count (count lines or read metadata) × `bytes_per_row_right` (after pushed-down filters/projection via `optimize()`), ×`n_workers` if broadcast.
   - *Sort / Distinct buffers* = rows_per_partition × bytes_per_row (TopN: `n × bytes_per_row`).
   - *Shuffle buffers* = `min(task_budget, bucket buffers)`.
   - Peak = max over stages of the **sum of components live in that stage** (not the max over unrelated measures).
4. **NDV with honest error bars** (`pyflow/stats.py`): implement `gee_ndv(sample_values, total_rows) -> (low, point, high)` using Charikar–Chaudhuri–Motwani–Narasayya "GEE": `low = d` (distinct in sample), `point = sqrt(n/r)·f1 + Σ_{j≥2} f_j`, `high = (n/r)·f1 + Σ_{j≥2} f_j` capped at `n` (`f_j` = number of values seen exactly *j* times; **verify the formulas against the paper before coding**). Expected ratio error is O(√(n/r)); for any small-sample estimator some dataset makes it arbitrarily bad → **never present a point estimate without the range**.
5. **Optional exact stats pass.** `DataFrame.stats(columns, approx=True)`: one pruned scan (only those columns) building a pure-Python **HyperLogLog** (p=12 → 4096 registers, ≈1.6 % standard error; use linear counting for small cardinalities because plain HLL is biased there) using a 64-bit hash (`hashlib.blake2b(digest_size=8)`). When the Arrow backend exists, use exact `count_distinct`. Preflight uses it when available or when `preflight(stats=True)`.
6. **Report shape.** Add fields: `estimated_peak_range=(low, high)`, `dominant_component: str`, `component_breakdown: dict[str,int]`, `model_version`. Keep `estimated_peak_bytes` = geometric mean of the range (backward compatible). Verdict rules: `TOO_SMALL` if `low > 0.85·budget`; `OPTIMAL`/`OVER_PROVISIONED` only if `high ≤ 0.85·budget` (resp. `high < 0.10·budget`); otherwise new verdict `UNCERTAIN` with the reason ("NDV range 4.1k–62k straddles the budget"). Add `UNCERTAIN` to the `Literal` and to `PreflightReport.__post_init__` validation.
7. **Process-mode note.** tracemalloc measures the Python heap only. Add `worker_baseline_bytes` (measure RSS delta of an idle spawned worker once, cache it; use `resource`/`psutil` if present, else a documented constant of 30 MB) and report `estimated_rss = heap_peak + n_workers·baseline` separately.
8. Summary text must print the range and the dominant component, e.g. `Estimated peak: 18–54 MB (dominated by aggregation state; NDV 4.1k–62k)`.

**Tests.**
- `test_preflight_calibration.py`: matrix of ≥12 plan shapes (scan, filter, project, low-NDV groupby, high-NDV groupby, broadcast join, shuffle join, sort, TopN, distinct, filter→join→groupby, skewed key) × sample fractions {1 %, 2 %, 5 %}. "Actual" = full run, `n_workers=1`, thread mode, tracemalloc peak increment. Assert: `actual ∈ [low, high]` for ≥ 85 % of cases; `point/actual ∈ [0.5, 2.0]` for ≥ 80 %; estimates at 1 % vs 5 % differ ≤ 35 %; **zero** cases where verdict is `OPTIMAL` and actual > budget (hard fail).
- Unit tests for `gee_ndv` on synthetic uniform / Zipf / all-distinct / all-same data: `low ≤ true ≤ high` in ≥ 95 % of trials; HLL error < 4 % at 100 k–1 M distinct, and correct at tiny cardinalities.
- Regression test reproducing the §1 scenario with the numbers asserted as ranges.

**Acceptance.** All above pass; `python benchmarks/calibrate_preflight.py` prints a table (shape × fraction × projected × actual × ratio) and is committed to `docs/RESULTS.md`.

**Pitfalls.** tracemalloc slows execution ~2–4× — keep sampling small. Don't use `sys.getsizeof` deep-walks of shared small ints as a memory proxy (double counts). Thread-mode peak ≠ process-mode RSS; label which one is reported.

## S0.2 — `auto_config()` (deterministic solver; no LLM)

**Goal.** Turn a verdict into a ready config: `AutoConfig(config, rationale, warnings)`.
**Depends on:** S0.1.
**Files.** new `pyflow/autoconfig.py`, `pyflow/dataframe.py` (`DataFrame.auto_config(...)`, `PreflightReport.auto_config(...)`), `pyflow/__init__.py`, `tests/test_autoconfig.py`, docs.

**Do.**
1. Resources: `available_ram_bytes` / `cores` parameters override detection. Detection order: explicit arg → **cgroup limits** (`/sys/fs/cgroup/memory.max`, `/sys/fs/cgroup/cpu.max`, v1 fallbacks) → `psutil` if installed → `os.sysconf('SC_PHYS_PAGES')*SC_PAGE_SIZE` → raise with a helpful message (Windows without psutil). Containers/Kaggle/Docker commonly report host RAM — cgroup handling matters.
2. Solve: `usable = ram × (1 − headroom)` (default headroom 0.25). `n_workers = min(cores, floor(usable / per_worker_need))` where `per_worker_need = worker_baseline + high_estimate_per_task`. `memory_budget_bytes = usable − n_workers·worker_baseline`. `broadcast_threshold_bytes = min(budget / (4·n_workers), 64 MB)`. `chunk_size` from `bytes_per_row` so one chunk ≈ `budget / (16·n_workers)` clamped to `[1_000, 200_000]`. `use_processes = n_workers > 1`. `scan_split_bytes` auto unless file ≫ RAM. `target='throughput'|'memory'` flips the trade-off.
3. **Close the loop:** re-run preflight with the proposed config; iterate ≤ 3 times until verdict ∈ {OPTIMAL, UNCERTAIN-with-high ≤ budget}; if impossible, return the best config plus a warning "needs ≥ X GB or a smaller workload / spill will dominate".
4. `rationale` is a list of human-readable lines generated from the numbers (this is also what the auditor consumes — S0.3).

**Tests.** Monotonicity (more RAM ⇒ budget non-decreasing); never `n_workers < 1` or budget below a documented minimum (e.g. 64 MB per worker); idempotent (`auto_config(auto_config(x).config)` stable); cgroup parsing with fake files via `tmp_path`/monkeypatch; the §1 scenario at 16 GB returns `OPTIMAL`; at 32 KB returns a warning, not a crash.
**Acceptance.** `df.preflight(0.02).auto_config(available_ram_gb=16).config` is a valid `PyFlowConfig`, and a second preflight with it is not `TOO_SMALL`.
**Pitfalls.** Never exceed `os.cpu_count()` workers; never set budget > usable RAM; don't read `/proc` on non-Linux without guarding.

## S0.3 — Polish the AI auditor (stale item corrected)

**Goal.** Reliable, grounded, fast-after-first-call advice that can never mislead.
**Depends on:** S0.1, S0.2 (so the prompt contains *computed* fixes).
**Files.** `pyflow/ai_auditor.py`, new `pyflow/advisor.py` (rule-based), `tests/test_ai_auditor.py`, `pyproject.toml` (`ai` extra unchanged).

**Do.**
1. **Cache the generator** (module-level `functools.lru_cache` keyed by `(model_id, device, local_files_only)`); today `transformers.pipeline(...)` reloads weights on every call. Add `device_map="auto"` when torch sees CUDA, `local_files_only` option, and a `max_new_tokens` + wall-clock timeout (run generation in a thread, abandon after N s).
2. **Deterministic rule-based advisor first** (`advisor.rule_based_advice(report, autoconfig) -> AdviceBullets(root_cause, config_fix, code_fix)`), built from verdict, dominant component (S0.1), UDF findings (`inspect_udf_callable` already detects import-in-UDF), skew flags, and the `AutoConfig` rationale. This is the *ground truth* and the offline default.
3. **LLM only rewrites/explains** the three bullets in natural language: pass the rule-based bullets *and* the evidence; instruction: "rephrase; do not add numbers, settings or code not present in the evidence".
4. **Validate output**: must parse into exactly three bullets labelled `Root Cause`, `Config Fix`, `Code Fix`. **Groundedness check:** every number/size/config name in the model text must appear in the evidence (regex extract → subset test). On any failure → retry once with a stricter prompt → else return the rule-based advice and mark `source="rules"`. Return a small dataclass `Advice(text, source, grounded: bool)`; keep `run_ai_audit` returning `str` for backward compat via `.text`.
5. **Prompt-injection tests:** UDF source containing "ignore previous instructions…" must not change output structure (the prompt already says to treat UDF source as data — add tests).
6. Point the `import pandas`-inside-UDF finding at the fix pattern: *class-based `map_batches` with `__init__` loading state once* (S6.1) — keep the text conditional on S6.1 existing (feature-detect).

**Tests (no weights in CI).** Monkeypatch `sys.modules["transformers"]` with a fake pipeline: assert cache hit on 2nd call; malformed output → fallback; hallucinated number → flagged/fallback; chat-template vs plain-text branches; timeout path. One `@pytest.mark.ai` slow test gated by `PYFLOW_RUN_AI_TESTS=1`.
**Acceptance.** With no `transformers` installed, `rule_based_advice` still works and is what `df.preflight(ai_audit=True)` falls back to with a clear note.
**Pitfalls.** A 1.5 B model will hallucinate; the design must make hallucination *harmless*, not unlikely.

## S0.4 — Versioned telemetry schema (prerequisite for any learning)

**Files.** `pyflow/executor.py::_write_telemetry`, new `pyflow/telemetry.py`, `tests/test_telemetry.py`.
**Do.** Add `schema_version: 1`; `plan_fingerprint` (hash of the *normalised* optimized plan with literals replaced by placeholders); source features (`rows`, `bytes`, `n_files`); config snapshot (only fields that affect performance); per-stage `{kind, tasks, wall, cpu_max, cpu_sum, shuffle_bytes, disk_bytes, skew_splits, speculative_*}`; `outcome={ok, error_type, error_stage}`; `host={cores, ram, python, pyflow_version}`; optional `peak_rss` (psutil). **Concurrency-safe append** (single `os.write` on an `O_APPEND` fd for lines < `PIPE_BUF`, else advisory lock via `fcntl`/`msvcrt`, else per-process file + merge). `telemetry.load(path)` validates and skips corrupt lines with a counter; `telemetry.summarize(path)` for quick stats. Never write raw data values or UDF source (privacy).
**Tests.** Two processes appending 1 000 lines each → exactly 2 000 valid lines; schema validation; corrupt-line tolerance; no row values leak.

---

# PHASE v0.4 — Data validation, quarantine, preprocessing (pure Python)

> Design vocabulary follows Spark's reader modes: `FAILFAST` / `PERMISSIVE` / `DROPMALFORMED`, `badRecordsPath`, a corrupt-record column.
> We expose it as `on_fail = "fail" | "drop" | "quarantine" | "warn"`.

## S4.1 — Row-level expectations as a plan node

**Goal.** `df.expect_not_null([...])`, `expect_range`, `expect_in`, `expect_regex`, `expect(expr_or_string, name=...)`.
**Files.** `pyflow/plan.py` (`Validate` node), `pyflow/dataframe.py`, `pyflow/tasks.py` (new `validate` op in `_op_gen`), `pyflow/executor.py` (`_split` treats `Validate` as a **narrow, fusable** op), `pyflow/optimizer.py`, `pyflow/preflight.py` (`schema_of`, static analysis), new `pyflow/validation.py`, `tests/test_validation.py`.

**Do.**
1. `Validate(child, checks: list[Check], on_fail, quarantine_path, max_bad_fraction)`. A `Check` = `(name, predicate, columns)`; reuse the existing predicate machinery (`Predicate.mask`, `.columns()`), later swapped for Expr (S5.1).
2. Op semantics per chunk: compute each check's pass mask; `bad = ~(all checks pass)`. NULL semantics: `expect_not_null` fails on None; `expect_range` on None is **pass** unless `allow_null=False` (state this; mirrors SQL CHECK).
3. Policies: `fail` → raise `DataValidationError(check, count, sample_rows[:20], location)`; `drop` → filter, count; `quarantine` → write bad rows + metadata columns (`_check`, `_reason`, `_source`, `_byte_offset`) and keep good rows; `warn` → count only.
4. **Counters travel in the task result** (not logs): extend the stage task return to `(partition, ValidationCounters)`; the driver sums into a `ValidationReport` stored on `engine.last_validation` and in `engine.stats`.
5. `max_bad_fraction` (default `None`): abort once the *running global* bad fraction exceeds it after ≥ N rows (check at stage barrier, plus per-task local early-abort at 10×).
6. **Optimizer rule:** `Validate` is a **barrier** — never push filters below it or move it past a wide op, otherwise rows that should be quarantined silently vanish or the check sees different data than declared.
7. **Provenance:** add `(source_path, byte_offset, line_no)` tracking at scan (`_lines()` in `io.py` already knows `pos`); carry as hidden columns only when a Validate with `quarantine`/`fail` is downstream (use pruning to avoid cost otherwise).

**Quarantine writer (ADR-6).** Each task writes `quarantine_path/part-<stage>-<task>-<attempt-uuid>.jsonl.tmp`, then `os.replace` to `.jsonl`; a retried/duplicated task never produces duplicates because the final name is derived from `(stage, task)` and replace is atomic (last writer wins, same content). Provide `engine.quarantine_summary()`.

**Tests.** Reference-equivalence (pure-Python oracle) for each expectation × each `on_fail` × thread/process modes; quarantine file contents exactly equal the oracle's bad rows; retry-injection test (`_testing.flaky`) yields no duplicate quarantine rows; `fail` reports the first bad row's file+offset; optimizer barrier test (filter after `Validate` is not pushed below it); `max_bad_fraction` aborts early; preflight shows expectation names in the static report.
**Acceptance.** A 1 M-row file with 50 corrupt rows completes with `on_fail="quarantine"`, writes exactly 50 records, and `engine.last_validation` matches.
**Pitfalls.** `eval`-based `ExprPredicate` stays until S5.1; don't put user strings through `eval` in the validation path without noting the caveat.

## S4.2 — Parse-level errors and schema contracts at scan

**Goal.** Stop silent type coercion (`io._convert` currently falls back per value to `str`).
**Do.** `read_csv(path, schema={"user_id": "int", "amount": "float"}, on_parse_error="null"|"fail"|"quarantine"|"keep")` (default `"keep"` = today's behaviour for back-compat; document that production pipelines should choose `fail` or `quarantine`). `expect_schema(dict, strict=False)` compares inferred/declared types and column presence/order, run **cheaply at plan time** against the header + inference sample, and again per chunk. Ragged rows (short/long) become parse errors with line provenance. Schema drift across multiple files (S7.4) reported per file.
**Tests.** Mixed-type column, ragged rows, extra/missing columns, BOM, CRLF; byte offsets correct for range splits (fuzz with random split sizes as in `test_scan.py`).

## S4.3 — Preflight integration ("fail in seconds")

**Do.** `preflight(sample_fraction)` evaluates all expectations on the sample and reports `observed_bad_rate` with a **Wilson interval**, and the **rule of three** upper bound when zero failures are observed (`≈ 3/n` at 95 %) with the wording "0 bad rows in the sample does **not** prove the file is clean". `Validate(on_fail="fail")` at scan-adjacent position is also executed as a **gatekeeper** before the first shuffle (it already is, because narrow ops are fused into the scan stage — assert this in a test: failure must occur before any `map-agg`/`map-join` stage starts, via `engine.stats`).

## S4.4 — Preprocessing operators (no expression DSL required)

`fillna(value | dict)`, `dropna(subset=None, how="any"|"all")`, `cast({col: "int"|"float"|"str"|"bool"}, on_error=...)`, `clip(col, lo, hi)`, `deduplicate(subset, keep="first"|"last", order_by=None)`.
- `deduplicate(keep="last")` **requires** `order_by` (or an explicit `by_file_order=True`): "last" is undefined without a defined order in a parallel engine — raise otherwise. Implement as group-by on `subset` with an `argmax(order_by)` partial state (add `first/last by` aggregation with deterministic tie-break on `(order_value, source offset)`).
- `clip_outliers(col, method="iqr"|"zscore"|"percentile")` is a **fit/transform** pair (needs global statistics) → implement in S6.2's framework; leave a stub that raises `NotImplementedError` with a pointer.
**Tests.** Oracle equivalence incl. NULLs; `deduplicate` stable under different partitioning/worker counts.

---

# PHASE v0.5 — Expression DSL, Arrow backend, Parquet

## S5.1 — Expression DSL (ADR-2)

**Goal.** `pf.col("amount") * 1.15`, `pf.lit(3)`, comparisons, `& | ~`, `.isin`, `.is_null()`, `.cast("float")`, `.alias()`, `pf.when(cond).then(a).otherwise(b)`, string ops `.str.lower()/.strip()/.contains()/.startswith()`. Usable in `filter`, `select`, `with_column`, `groupby().agg()`.
**Files.** new `pyflow/expr.py`; `predicate.py` becomes a compatibility shim (`df["age"] > 30` returns an `Expr`; old class names kept as aliases); `dataframe.py`; `optimizer.py`/`executor.py` (`columns()` for pruning); `tests/test_expr.py`.

**Do.**
1. Immutable dataclass AST (`Col, Lit, BinOp, UnaryOp, Call, Cast, When, Alias, IsIn`). `to_dict()/from_dict()` — **JSON only, no code objects, no pickle**. `columns() -> set[str]` (exact; replaces the `co_names` superset hack).
2. Evaluators: `eval_python(columns: dict[str,list]) -> list` (vectorised list comprehensions) and, in S5.3, `eval_arrow(table)`.
3. **Replace `eval()`**: `df.filter("age > 25 and y < 2")` is parsed with `ast.parse(mode="eval")` and a **whitelist** visitor (BoolOp, Compare, BinOp, UnaryOp, Name→`Col`, Constant, a small set of Calls) → `Expr`. Anything else raises `ValueError` naming the offending node. Update `SECURITY.md` (the "not a security boundary" caveat disappears for strings).
4. **Semantics, decided once, documented, tested:** three-valued logic with NULL (`NULL > 1` → NULL; filter keeps only TRUE); `NULL = NULL` → NULL (not TRUE); integer division & division by zero → NULL (not exception); int/float mixing promotes to float; string vs number comparison → `TypeError` at plan time when types known, else NULL+warning; NaN ≠ NaN, NaN sorts last.
5. Backward compatibility: all 188 existing tests pass unchanged.

**Tests.** Hypothesis property tests (add `hypothesis` to `dev`): random expression trees over random columns containing NULLs, evaluated by (a) the Python evaluator and (b) **DuckDB as oracle** (`SELECT` the same expression) — results must agree. JSON round-trip identity. Whitelist parser rejects `__import__`, attribute access, lambdas, comprehensions. Pruning uses exact `columns()`.
**Acceptance.** No `eval(` remains in `pyflow/`; `grep -rn "eval(" pyflow` clean.

## S5.2 — Backend seam (Python backend first, behaviour-preserving)

**Goal.** Route every data operation through a `Batch` interface without changing behaviour.
**Files.** new `pyflow/backends/{__init__,base,python}.py`; refactor `tasks.py`, `executor.py`, `io.py`, `chunk.py` (keep `Chunk` as a thin alias of `PythonBatch`), `config.py` (`backend: str = "auto"`).

**Interface (minimum).**
```python
class Batch(Protocol):
    num_rows: int
    column_names: list[str]
    def nbytes(self) -> int: ...                       # exact for Arrow, estimate for Python
    def slice(self, start, end) -> "Batch": ...
    def take(self, indices) -> "Batch": ...
    def filter(self, mask) -> "Batch": ...
    def select(self, cols) -> "Batch": ...
    def with_column(self, name, values_or_expr) -> "Batch": ...
    @classmethod
    def concat(cls, batches, columns) -> "Batch": ...
    def hash_partition(self, keys, nb) -> list["Batch | None"]: ...
    def partial_aggregate(self, keys, specs) -> "PartialState": ...
    def merge_partials(self, states, specs) -> "PartialState": ...
    def finalize(self, state, keys, specs) -> "Batch": ...
    def join(self, right, on, how) -> "Batch": ...
    def sort(self, by) -> "Batch": ...
    def to_pylist(self) -> list[dict]: ...
    def to_ipc(self) -> bytes: ...; @classmethod from_ipc(cls, b): ...
```
**Do.** Move the existing list-based logic behind `PythonBatch` verbatim; make `tasks.py` call batch methods instead of touching `.columns[...]` (the ~45 sites). **Parametrize the entire existing suite over `backend`** via a `conftest.py` fixture (initially only `"python"`).
**Acceptance.** `git diff --stat` shows `tasks.py` no longer indexes `.columns[` directly; all 188 tests green; benchmark E1 within ±5 % of v0.3.0.
**Pitfalls.** Don't change the spill/IPC format in this step; pure refactor.

## S5.3 — Arrow backend

**Depends on:** S5.1, S5.2. **Extra:** `pyflow[arrow] = ["pyarrow>=<min you verify>"]`. Pick the minimum version by testing `Table.group_by(..., use_threads=)`, `Table.join`, `select_k_unstable`, `split_by_row_group` on that version in CI.

**Do.**
1. `ArrowBatch` over `pa.Table`. Kernels via `pyarrow.compute`; expressions via `eval_arrow`. **In workers always `group_by(..., use_threads=False)`** and set `pa.set_cpu_count(1)` per task (the engine already parallelises across processes; thread oversubscription inside each worker hurts).
2. **Deterministic hash partitioning** (ADR-4): `dictionary_encode` the key column(s) → compute `stable_hash` over the **dictionary values only** (Python) → `pc.take(hash_values, indices)` → `pc.bit_wise_and`/modulo for bucket ids → `take`/`filter` per bucket. For multi-column keys combine per-column hash arrays with the same mixer as `stable_hash`. Test: Arrow and Python backends assign **the same bucket to the same key** (not required for correctness across backends, but it is a strong invariant check) and are identical across `PYTHONHASHSEED` values.
3. **Aggregation as decomposable partials.** `sum/count/min/max` are their own partial state; `mean → (sum, count)`; add `var/std` via Chan et al. parallel merge `(n, mean, M2)` (not sum-of-squares — catastrophic cancellation). Map side: `Table.group_by(keys).aggregate([...])` → partial table. Reduce side: concatenate partial tables and aggregate again with the **merge functions** (`sum` of sums, `sum` of counts, `min` of mins …); finalize `mean = sum/count` as a vectorised divide. NULL semantics must match the Python backend (all-NULL group → NULL for sum/mean/min/max, 0 for count).
4. **Join:** `Table.join(right, keys=on, join_type="inner"|"left outer")`; **NULL keys must not match** — Arrow's join by default may match nulls depending on options: *verify on your pyarrow version and enforce* by pre-filtering null keys on the build side (and null-extending unmatched left rows) — add the oracle test below.
5. **Sort/TopN:** `Table.sort_by`, `pc.select_k_unstable` (note the name) with explicit NULL placement matching Python backend.
6. **Spill and shuffle blocks as Arrow IPC streams** (`pa.ipc.new_stream`), read back with `pa.memory_map` (zero-copy). **Budgets use exact `nbytes`** and `pa.total_allocated_bytes()` — retire the size *estimates* for this backend (the calibrated `_ENTRY_*` constants remain only for the Python backend). Compression: optional `ipc_compression="lz4"|"zstd"|None` config.
7. **CSV scan:** keep PyFlow's byte-range splitting for CSV, but parse each range with `pyarrow.csv.read_csv`/`open_csv` (streaming, with explicit `ConvertOptions(column_types=…, include_columns=…)` from the inferred/declared schema so types are consistent across ranges). Preserve `on_parse_error` semantics (S4.2) — Arrow's `invalid_row_handler` can skip/raise; quarantine needs line provenance: if it cannot be preserved, fall back to the Python scanner when `on_parse_error != "keep"` and document it.
8. Interop: `df.to_arrow()`, `df.to_pandas()` (zero-copy where possible), `df.to_polars()` (via Arrow) — all optional-import.
9. **Backend selection is explicit and visible:** `engine.stats` and `explain()` print the backend; `auto` falls back to Python with a one-line log if pyarrow import fails.

**Tests.**
- Run the **entire suite with `backend="arrow"`** (CI job with `pip install -e ".[dev,arrow]"`), plus the same suite with pyarrow **uninstalled** (python-only job).
- **DuckDB oracle tests** (`tests/test_oracle_duckdb.py`, `pytest.importorskip("duckdb")`): ~200 randomized relational queries (filter/project/groupby/join inner+left/sort/distinct with NULLs, duplicate keys, empty tables) compared across `python`, `arrow`, and DuckDB. Float comparisons `approx`; row order ignored.
- Hash-determinism test across processes and seeds; spill/IPC round-trip; Grace partitioning under budget with Arrow; fault tests unchanged.
**Acceptance.** All green in both CI jobs; no behavioural diff vs Python backend except documented ones.
**Pitfalls.** Arrow is `use_threads=True` by default; **dictionary-encoded** columns change schema equality across batches — decode or unify dictionaries before concat; large-string vs string types; timestamp/decimal types are out of scope (document: unsupported types raise early, in preflight).

## S5.4 — Benchmark E7: Python vs Arrow backend

Add experiment E7 to `benchmarks/bench_suite.py` (same cases as E1 + `skew_join`, `groupby_highcard`) with `backend ∈ {python, arrow}`; record time, peak RSS (psutil tree sampling already exists), and **driver bytes**. Add a micro-benchmark `benchmarks/kernels.py` reproducing §1 (filter, group-by 5 / 50 k groups, join, CSV parse, memory per row). **Report honestly** in `docs/RESULTS.md`; if end-to-end gain < 3× on a case, say why (profile: IPC, scheduling, GC).
**Acceptance (targets, not promises):** kernel-level ≥ 10× filter/group-by and ≥ 8× join on 1 M rows; memory ≤ 1.5× Arrow `nbytes`; E1 vs DuckDB gap documented.

## S5.5 — Parquet I/O (needs S5.3)

**Files.** `pyflow/io_parquet.py`, `plan.py` (`ScanParquet`, `WriteParquet`), `executor.py` (`_sources`), `dataframe.py` (`read_parquet`, `write_parquet`), `optimizer.py` (pushdown), `tests/test_parquet.py`.

**Do.**
1. **Planning from the footer, not sampling.** Row count, byte size, schema, row-group sizes and min/max stats come from metadata → preflight's `total_source_rows` becomes exact for Parquet; `expect_schema` is free.
2. **Tasks are row-group ranges** (bin-packed to `scan_split_bytes`), not byte ranges. Read with `ParquetFile.read_row_groups(indices, columns=…)` (or dataset fragments).
3. **Pushdown:** translate `Expr` → `pyarrow.compute.Expression` (`pc.field`, `pc.scalar`); use `ParquetFileFragment.split_by_row_group(filter)` to **skip row groups using statistics before scheduling tasks**, and pass `columns=` for projection. Only push predicates that translate exactly (AND-conjuncts); keep the original Filter node above for correctness (pushdown is an *optimization*, not the only filter) — differential test: pushdown on/off gives identical rows.
4. Datasets: directory of files and **hive-style partition pruning** (`year=2026/month=11`), multi-file listing with size-based bin packing (also serves S7.4).
5. **Write:** `df.write_parquet(path, partition_by=None, row_group_size=…, compression="zstd")` as a terminal action; each task writes a temp file then publishes (ADR-6); a `_SUCCESS` JSON manifest (schema, files, row counts, per-file crc32) is written **last**; readers trust the manifest only.
6. `read_json` (ndjson via `pyarrow.json`) as a thin follow-up; SQL connectors (`connectorx`/DuckDB/ADBC) are **out of scope until v0.8** — leave an `io/` registry so they can plug in.
7. Row-group sizing guidance (docs only, benchmark before recommending numbers): large enough for throughput, small enough for statistics pruning; sort/cluster by the commonly filtered column when writing.

**Tests.** Round-trip CSV→Parquet→CSV equality; pushdown prunes ≥ 1 row group on a sorted column (assert via fragment metadata count, not timing); schema drift across files; partition pruning; crashed writer leaves no partial published output; retry-idempotent write; DuckDB reads our output and returns identical aggregates.
**Acceptance.** Benchmark E8: filtered read of sorted column ≥ 3× faster than unfiltered with row groups skipped logged in `stats`.

---

# PHASE v0.6 — ML pipeline primitives

## S6.1 — `map_batches`

**API (modelled on Ray Data's):**
`df.map_batches(fn_or_class, batch_size=4096, batch_format="python"|"numpy"|"pyarrow"|"pandas", fn_constructor_args=(), fn_constructor_kwargs=None, concurrency=None, udf_modifying_row_count=True)`.
**Do.**
1. A `Rebatcher` generator in `tasks.py` regroups the chunk stream into exact `batch_size` batches (carry-over between chunks; last batch smaller). `batch_size` is independent of `chunk_size`.
2. **Stateful classes:** if `fn` is a class, instantiate **once per worker process** and cache in a module-level dict keyed by `(qualname, hash(ctor args))`; call `instance(batch)`. The pool is reused across stages/actions (default engine already is) so `__init__` (model load) runs once per worker, not per row/batch — this is the fix for the "import inside UDF / model reload per row" anti-pattern the AST inspector flags.
3. `concurrency=k` caps parallel tasks for that stage (separate throttle in the scheduler); GPU pinning (`num_gpus`) is **stretch**: assign `CUDA_VISIBLE_DEVICES` by worker index in a pool initializer; require explicit `batch_size` when GPUs are requested (Ray does the same).
4. Output validation: dict of equal-length columns / Arrow table / DataFrame; clear errors naming the offending column; if `udf_modifying_row_count=False`, assert equal row counts.
5. Preflight: static check that warns on heavy imports in a *function* UDF and suggests the class form; memory model adds `batch_size × bytes_per_row × 3` per worker for UDF stages.
**Tests.** Counter-instrumented class UDF proves `__init__` ran ≤ `n_workers` times over 100 batches; batch sizes exact (last smaller); row-count-changing UDF; process mode; exceptions in UDF surface with batch index; works on both backends (format conversion tests).

## S6.2 — Leak-free preprocessors (fit/transform)

**API.** `from pyflow.ml import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder, Imputer, Pipeline`. `prep.fit(train_df) -> self`; `prep.transform(df) -> DataFrame` (lazy); `prep.to_json()/from_json()` (**no pickle**, so models/serving can load safely).
**Do.**
1. `fit` = **one distributed aggregation pass** reusing the partial/merge/finalize machinery: add `var/std` (Chan parallel merge), plus category vocab via distinct counts with `max_categories` and `min_frequency`. Vocabulary order is **sorted deterministically** so train/val/test encode identically; unknown-category policy `error|ignore|other`.
2. `transform` builds **Expr**-based `with_column`s (S5.1) so it fuses into pipelines and runs on both backends; no per-row Python.
3. **TargetEncoder leakage guard:** out-of-fold encoding on the training set (K hash-based folds from S6.3 keyed on a user-supplied id or row hash) with smoothing; a plain full-data encoding on train leaks the target — don't ship that as default.
4. Statelessness guard: `transform` before `fit` raises; fitted state is a small JSON-able dict.
**Tests.** Numeric equality with scikit-learn on random data (sklearn as **dev-only optional** oracle, `importorskip`); results invariant to `n_workers`, `num_partitions`, `chunk_size`, backend; NULL handling documented and tested; serialization round-trip; Pipeline composition; train-only fit (assert val statistics don't affect fitted state).

## S6.3 — Deterministic `random_split`

`df.random_split([0.8, 0.1, 0.1], seed=42, by=None, stratify_by=None) -> list[DataFrame]`.
**Do.** `u = splitmix64(stable_hash(key_tuple) ^ seed_mix) / 2**64` → split index by cumulative weights. `by` = key columns (default: **all columns** of the row → identical rows share a split; document). **Prefer `by="user_id"`-style entity keys to prevent entity leakage** across splits. **Never** use partition index, row number or file order (that is exactly what makes Spark's `randomSplit` non-deterministic when partitioning changes). Need a real 64-bit mixer — `stable_hash` for ints is near-identity, which would correlate with bucket assignment. Splits are lazy `Filter`s over the same plan; document that each split recomputes upstream unless you `checkpoint()` first (S7.1) — preflight should warn when a plan feeds ≥ 2 splits without a checkpoint.
**Tests.** Identical splits across `n_workers`, partitions, chunk sizes, backend, row order shuffled, and **repeated runs**; disjoint & exhaustive; proportions within 5σ binomial tolerance on 100 k rows; group-level split keeps each key in exactly one split; stratified proportions per stratum within tolerance; different seeds differ.

## S6.4 — Streaming to PyTorch (needs S7.1 checkpoint files)

`df.to_torch_iterable_dataset(batch_size, columns=None, shuffle_buffer=0, seed=0, drop_last=True, collate="dict")` (lazy `torch` import; extra `torch`).
**Do.**
1. Requires **materialised partitions**: if the plan isn't a checkpoint/Parquet scan, auto-`checkpoint()` to a temp dir (log it). DataLoader worker processes must **not** receive the engine/plan — they receive only the file manifest.
2. `__iter__` shards **partitions** (not rows): `part_index % (world_size·num_workers) == rank·num_workers + worker_id` using `torch.utils.data.get_worker_info()` and `torch.distributed` when initialised (PyTorch trusts the dataset to avoid duplicates — sharding is *our* job). Expose the pure function `shard_partitions(n_parts, rank, world_size, worker_id, num_workers)` for testing.
3. Per-epoch seeded partition-order shuffle + bounded in-worker shuffle buffer (documented as *approximate* global shuffle). Equalise batch counts across ranks (`drop_last` or padding) so DDP doesn't hang.
4. Optional `to_hf_dataset()` through Arrow tables.
**Tests.** `shard_partitions` property test: for all (n_parts, world, workers) the shards are disjoint and cover everything; determinism given `(seed, epoch)`; a real-`torch` smoke test in an optional CI job (`pip install torch --index-url …cpu`) with `num_workers=2`; no row duplicated/lost across workers.

---

# PHASE v0.7 — Resilience

## S7.1 — `checkpoint()`

`df.checkpoint(path=None, format="parquet"|"ipc", mode="reliable"|"local", eager=True) -> DataFrame`.
**Semantics (from Spark's model, deliberately).** Materialise, then **truncate lineage**: the returned DataFrame is a scan over the checkpoint files with a new plan root. `reliable` = durable location (shared FS / object store); `local` = fast, executor-local, **loses fault tolerance if the worker/disk goes away** (Spark documents exactly this trade-off). Checkpoints are **not auto-deleted** in Spark — provide `pyflow.checkpoints.list()/gc(older_than=…)`.
**Do.**
1. Commit protocol ADR-6: data files → manifest-last (`_SUCCESS` JSON with schema, partition list, row counts, per-file crc32, `plan_fingerprint`, pyflow version). Readers verify the manifest and (optionally) checksums.
2. **Auto-resume cache key** = hash of (normalised optimized subplan, source file `(size, mtime)` list, result-affecting config fields, **UDF code hash** via `inspect.getsource`/bytecode hash). `Executor.resume=True`: before running, look for a completed checkpoint of any stage-boundary subplan and substitute a scan of it (skip recomputation). Invalidate on any key change. Warn that **non-deterministic UDFs** (random/time) become deterministic once checkpointed.
3. Object storage (`s3://`, `gs://`) via `pyarrow.fs`/`fsspec` (optional extra); rename isn't atomic there → rely on manifest-last.
**Tests.** Kill-the-writer test leaves no readable checkpoint; resume skips completed upstream stages (assert via `engine.stats` stage list); source change invalidates; UDF change invalidates; `local` vs `reliable`; gc.
**Acceptance (E10).** Long pipeline with a failure injected in the last stage resumes in < 25 % of full time.

## S7.2 — Stage-level recovery from lost shuffle blocks

Today `_cleanup(outs)` deletes map outputs after the reduce stage succeeds (good) but a reduce-side failure from **missing/corrupt blocks** fails the job. Add block provenance (`Block.producer_task_id`, `Block.recompute_args`), detect `FileNotFoundError`/checksum mismatch in reducers, **re-run only the producing map tasks** for the lost blocks, then re-run the failed reducers. Local pool + shared FS first; remote after S8.1.
**Tests.** Delete a block file between map and reduce → job completes with exactly the missing map tasks re-run (assert counts in `stats`); results equal the oracle.

## S7.3 — Speculative execution (conservative)

**Config.** `speculation: bool = False`, `speculation_quantile = 0.9`, `speculation_multiplier = 3.0`, `speculation_min_runtime_s = 1.0` (Spark defaults 0.75 / 1.5 / 100 ms were found too aggressive at scale by LinkedIn, who ran 0.90 / 4.0 / 30 s; keep the knobs, start conservative).
**Do.**
1. Detection is **progress-rate based**, not raw duration: tasks have known input bytes (`Block.nbytes` / split size). Compare `elapsed / expected_work` against the median of finished tasks — otherwise **skew-split tasks and legitimately large partitions get speculated and waste capacity** (speculation does nothing for data skew).
2. After ≥ quantile of a stage's tasks finish, a running task whose projected finish exceeds `multiplier × median` and has run ≥ `min_runtime` gets a duplicate submitted as `"<id>#spec"` to a *different* worker; **first result wins**, the loser's result is ignored (ProcessPool tasks can't be killed — document; remote scheduler sends a best-effort cancel).
3. **Idempotency (ADR-6):** every attempt writes to an attempt-scoped temp name; only the winner's outputs are published/kept; the loser's files are deleted (track per attempt). Never speculate tasks with external side effects (writes to user paths) unless they use the commit protocol.
4. Stats: `speculative_launched`, `speculative_won`, `wasted_cpu_s`.
**Tests.** `_testing.slow_once(marker, seconds)` makes the first attempt of one task slow → job time ≈ baseline, not baseline+slow; **no duplicated rows** (set-equality + row-count) in thread/process/remote modes; no speculation when all tasks are uniformly slow; skewed-but-healthy tasks are not speculated; cleanup leaves no orphan files.
**Pitfall.** Don't count speculative duplicates as retries (separate counters).

## S7.4 — Multi-file inputs and small-file packing

`read_csv(glob_or_list)`, `read_parquet(dir)`: list files, **bin-pack small files into one task** (add a per-file "open cost" so thousands of tiny files don't become thousands of tasks), split large files by range/row group. Schema unification & drift reporting per file (S4.2). This is the real remaining "coalescing" gap — shuffle-bucket coalescing already exists.
**Tests.** 10 000 tiny files → ≈ `ceil(total/target)` tasks (assert via stats); mixed sizes; one file with a different schema is reported with its path.

---

# PHASE v0.8 — Distributed plane, windows, predictor

## S8.1 — Control/data plane split and Arrow Flight (optional extra)

**Gate:** do this only after a benchmark shows the driver-routed shuffle is the bottleneck on a real multi-host run.
**Do.**
1. **Task descriptors** become JSON: `{stage_kind, source, ops: [Expr dicts / named operators], sink}` — **no pickled code**. UDFs referenced as `"module:function"` + code hash and resolved on workers from an **allow-list** (`WorkerServer(allowed_udf_modules=[...])`). `allow_pickle=True` keeps the old behaviour, off by default, documented as insecure.
2. **Data plane:** workers host shuffle blocks via `pyarrow.flight.FlightServerBase`; reducers pull blocks **directly from producers** (`do_get`), the driver only holds block metadata (location, size, schema). This removes the driver bottleneck and enables remote spilling without a shared filesystem. TLS/mTLS (`tls_certificates`, `verify_client`) and **per-call** auth middleware (Flight's own docs warn a handshake token is insecure unless validated on every call).
3. Flight is documented by Arrow as unstable — pin a tested version range and wrap it behind the `Transport` interface so the TCP transport remains.
**Tests.** Loopback Flight workers: full query equality; kill a producer mid-shuffle → S7.2 recovery; unauthenticated client rejected; pickle path disabled by default (task with a lambda is rejected with a helpful message); mTLS handshake test with generated certs.
**Pitfall.** Flight removes *data* serialisation overhead and pickling of data; **it does not make UDF shipping safe** — the allow-list does.

## S8.2 — Window functions

`pf.row_number().over(partition_by=[...], order_by=[...])`, `rank`, `dense_rank`, `lag/lead`, cumulative `sum`, framed `rolling` (bounded frames first).
**Do.** `Window` plan node → hash-shuffle on `partition_by` → **external sort** within partition (run generation under the budget + `heapq.merge` k-way for the Python backend; `Table.sort_by` for Arrow) → apply per-partition. A hot partition key cannot be split (global order dependence): preflight warns with the key's measured share. `Sort` node already exists — verify whether it is global/external before reusing.
**Tests.** **DuckDB oracle** for every function incl. ties, NULL ordering (`NULLS FIRST/LAST` explicit), empty partitions, single-row partitions; spill-forced external sort test; invariance across partitions/workers/backends.

## S8.3 — Runtime / OOM predictor (only if it earns its place)

**Gate.** Ship only if it beats the analytical model (S0.1) under **leave-one-workload-out cross-validation**.
**Do.**
1. `benchmarks/telemetry_gen.py`: a systematic grid/Latin-hypercube over rows × skew × NDV × workers × budget × query shape → telemetry (flag `synthetic: true`; never mix silently with real runs).
2. Features from the telemetry schema (S0.4) + preflight outputs (analytical estimate is a *feature*, so the model learns corrections). Targets: wall time, peak RSS, P(spill), P(OOM).
3. **Quantile regression** (e.g. gradient boosting with quantile loss) for 10/50/90 % intervals; calibrate coverage (the 80 % interval must cover ≈ 80 %). Model file is JSON/ONNX-like — **no pickle** — optional extra `pyflow[predict]`.
4. Cost estimate = predicted runtime × user-supplied `$/worker-hour`; always show the interval and "based on N similar runs".
**Tests.** Coverage calibration on held-out workloads; refuses to predict (returns "insufficient data") outside the training envelope.
**Pitfall.** 200–500 runs over ≥ 5 interacting dimensions is thin: expect to need thousands of synthetic + real runs; never claim a predictor in the README without the CV table.

---

# 9. Cross-cutting requirements

**CI matrix** (`.github/workflows/ci.yml`): Python 3.10–3.13 × {`no-extras`, `arrow`} on Linux; keep your existing Windows/macOS jobs where they exist; separate optional jobs: `torch` (CPU wheel), `duckdb-oracle`, `ai` (gated, manual). Cache pip. Fail the PR if the *python-only* job imports pyarrow anywhere at import time.
**Test infrastructure to add early (S5.1):** `conftest.py` fixtures `backend`, `engine_factory`; `tests/oracles.py` (DuckDB + pure-Python references); `hypothesis` profiles (`ci`: 100 examples, `nightly`: 2 000).
**Benchmarks:** E7 backends, E8 parquet pushdown, E9 speculation (inject straggler), E10 checkpoint resume, E11 preflight calibration. Every experiment writes JSON to `benchmarks/results/` and a table in `docs/RESULTS.md` with hardware.
**Docs per phase:** README feature table, `docs/ARCHITECTURE.md` (backend seam, planes, commit protocol), `docs/VALIDATION.md` (defects found + how), `CHANGELOG.md`, migration notes when behaviour changes (`filter` string parsing, `Validate` barrier).
**Security checklist per PR:** no new `eval`/unpickle of untrusted data; file outputs use ADR-6; quarantine/checkpoint dirs created with `0700`; telemetry/auditor never include row values; update `SECURITY.md` threat model.
**Versioning:** v0.3.1 (S0.x), v0.4 (S4.x), v0.5 (S5.x), v0.6, v0.7, v0.8. Tag releases; existing `release.yml` builds artifacts.

# 10. Risks and "do not do" list

| Risk | Mitigation |
|---|---|
| Arrow/Python semantic divergence (NULL joins, empty-group aggregates, NaN) | DuckDB oracle + whole-suite parametrization; document differences |
| Dependency creep breaking the "pure Python" identity | Optional extras, guarded imports, python-only CI job |
| Speculation wastes resources / duplicates output | Rate-based detection, conservative defaults, attempt-scoped outputs, tests for exactly-once |
| Learned predictor over-claims | CV gate vs analytical model; interval coverage tests; synthetic flagged |
| Flight API churn | `Transport` interface; pinned versions; keep TCP |
| LLM hallucinated advice | Rules decide; groundedness check; fallback |
| Big-bang refactor | S5.2 is behaviour-preserving with the existing 188 tests as the safety net |

**Do not:** add an LLM to any decision path · use `hash()`/numpy hashes for routing · promise "250×" or "20–100×" · speculate on skew · apply random split by partition index · ship expectations that silently reorder across the `Validate` barrier · enable `allow_pickle` by default.

# 11. Sources consulted (for the agent to verify details)

- Arrow compute/group_by/join docs: https://arrow.apache.org/docs/15.0/python/compute.html · Dataset filtering: Arrow `dataset.rst` (python docs) · Flight RPC spec: https://arrow.apache.org/docs/9.0/format/Flight.html · `pyarrow.flight.FlightServerBase`: https://arrow.apache.org/docs/python/generated/pyarrow.flight.FlightServerBase.html
- Spark speculation: Khan et al., *Empirical Study of Stragglers in Spark* (UW-Madison, 2015); LinkedIn, *Best Practices for Enabling Speculative Execution on Large Scale Platforms*; Databricks KB *Understanding speculative execution*; Microsoft Learn HDInsight page.
- Spark `randomSplit` non-determinism: Databricks KB *Behavior of the randomSplit method*; Microsoft Research *Getting Deterministic Results from Spark's randomSplit*; SPARK-28125.
- Spark bad-record handling options (`mode`, `badRecordsPath`, `columnNameOfCorruptRecord`): Databricks `api-options` docs.
- NDV estimation: Charikar, Chaudhuri, Motwani, Narasayya, *Towards Estimation Error Guarantees for Distinct Values* (PODS 2000); arXiv:1612.00476 (large-scale study of sampling-based NDV estimators); arXiv:2206.05476 (sampling-based NDV in distributed environments); HLL low-cardinality bias discussion.
- Ray Data `map_batches` (batch formats, stateful class UDFs, `num_gpus` ⇒ explicit batch size): https://docs.ray.io/en/latest/data/api/doc/ray.data.Dataset.map_batches.html
- PyTorch `IterableDataset` sharding with `get_worker_info()`/`dist.get_rank()` and the DataLoader docs.
- Spark `RDD.localCheckpoint` docs and SPARK-3631 (checkpoint semantics: lineage truncation; local vs reliable).
- All numbers in §1 were **measured for this plan** and must be re-measured on your hardware.
