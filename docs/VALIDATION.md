# How this was validated

The S0.2 preflight/MLlib branch passed the full `python -m pytest -q` suite:
**241 tests in 476.46 seconds** on Windows. The earlier S0.1 closeout run passed
208 tests in 572.73 seconds. Runtime varies by operating system and process startup
cost. The S0.2 validation also passed `compileall`, Ruff, `git diff --check`, and
a wheel build that includes all `pyflow.ml` modules. Approach:

* **Reference-equivalence.** Group-by (all aggregates, 1–2 keys, NULLs), global
  aggregates and inner/left joins (duplicate keys, NULL keys, colliding column names)
  are compared against independent pure-Python implementations across thread, static,
  adaptive, spill-forced and real-process configurations.
* **Differential pruning tests.** 14 query shapes run with `column_pruning` on and off
  must return identical rows.
* **Scan exactness.** Byte-range splits at every size from 1 byte up, with LF/CRLF,
  with/without trailing newline, blank/ragged rows, BOM, header-only, multi-line quotes.
* **Mechanism tests.** Coalescing/skew planners (unit), skew splitting end-to-end
  (inner/left/right-skew), Grace aggregation and Grace join branches proven exercised,
  spill leaves no files behind, spilling lowers measured peak memory.
* **Fault injection.** Transient/deterministic task failure, worker *process* crash,
  TCP worker killed mid-run, all workers dead, wrong/missing HMAC token, a full
  query across TCP workers while one is killed.
* **Cross-process hashing.** Subprocesses with different `PYTHONHASHSEED` agree on
  bucket assignment; process-pool queries on string keys match the reference.

## Defects the tests exposed (all fixed)

| # | Defect | Found by |
|---|---|---|
| 1 | Global aggregate emitted one row per spill sub-partition | randomised reference test |
| 2 | Plan nodes captured the *global* config: engine `num_partitions` was ignored | adaptive-vs-static test |
| 3 | Same flaw for `chunk_size` (whole file became one chunk, 13 MB scan peak) | memory probe |
| 4 | Grace-split write buffers were not bounded by the budget (spill did nothing) | tracemalloc probe |
| 5 | `count()` on a wide plan leaked result spill files | process-mode test |
| 6 | `WorkerServer.stop()` left the listener accepting (close() doesn't wake accept) | flaky test |
| 7 | Auth-mode mismatch deadlocked client and server | HMAC test hang |
| 8 | Reconnect loop could spin forever on a connection-killing task | design review while writing tests |
| 9 | Size model under-counted group memory by 30–45 % | measured with tracemalloc |

Defects in the original v0.1 (also fixed): string `filter` crashed on process
workers (code objects don't pickle); `limit(n)` was per-partition; NULL keys matched in
joins; `pip install -e .` failed; shuffle hashing happened only in the driver.

## Not validated / known gaps
Multi-core wall-clock scaling; real multi-machine networks (only loopback); Spark
comparison; datasets > RAM; files with multi-line quoted fields beyond the 1 MB sample
used for detection. See `docs/TECHNICAL_GUIDE.md` and `docs/ARCHITECTURE.md` for the limitations list.
