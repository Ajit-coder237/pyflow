"""Benchmark suite. Every case runs in a fresh subprocess (clean RSS, no warm caches
shared between engines); the median of --reps runs is reported.

  python benchmarks/bench_suite.py --data data --reps 3 --experiments all
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_case(engine, case, data, cfg=None, reps=3):
    runs = []
    for _ in range(reps):
        cmd = [
            sys.executable,
            os.path.join(HERE, "run_case.py"),
            "--engine",
            engine,
            "--case",
            case,
            "--data",
            data,
        ]
        if cfg:
            cmd += ["--cfg", json.dumps(cfg)]
        out = subprocess.check_output(
            cmd, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(HERE, ".."))
        )
        runs.append(json.loads(out.strip().splitlines()[-1]))
    runs.sort(key=lambda r: r["seconds"])
    med = runs[len(runs) // 2]
    med["all_seconds"] = [r["seconds"] for r in runs]
    return med


def stage(rec, kind):
    return next((s for s in rec.get("stages", []) if s["kind"] == kind), {})


def assert_equal_results(left, right, context):
    if left.get("result_signature") != right.get("result_signature"):
        raise AssertionError(f"PyFlow benchmark plans returned different rows: {context}")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def e1_baselines(data, reps, results):
    print("\n## E1  Baselines (median of %d)\n" % reps)
    pf = {
        "pyflow threads x1": dict(use_processes=False, n_workers=1),
        "pyflow procs x2": dict(use_processes=True, n_workers=2),
    }
    cases = ["scan_count", "filter_count", "groupby_mean", "groupby_highcard", "join_groupby"]
    rows = []
    for case in cases:
        row = [case]
        for name, cfg in pf.items():
            r = run_case("pyflow", case, data, cfg, reps)
            results.append(r)
            row.append(f"{r['seconds']:.2f}s / {r['peak_rss_mb']:.0f}MB")
        for eng in ("pandas", "duckdb"):
            try:
                r = run_case(eng, case, data, None, reps)
                results.append(r)
                row.append(f"{r['seconds']:.2f}s / {r['peak_rss_mb']:.0f}MB")
            except subprocess.CalledProcessError:
                row.append("n/a")
        rows.append(row)
    print(table(["case (time / peak RSS)"] + list(pf) + ["pandas", "duckdb"], rows))


def e2_coalescing(data, reps, results):
    print("\n## E2  Adaptive partition coalescing (tiny result, process workers x2)\n")
    rows = []
    for name, cfg in {
        "static, 64 partitions": dict(adaptive=False, num_partitions=64),
        "static, 200 partitions (Spark default)": dict(adaptive=False, num_partitions=200),
        "adaptive": dict(adaptive=True),
    }.items():
        r = run_case(
            "pyflow", "tiny_groupby", data, dict(use_processes=True, n_workers=2, **cfg), reps
        )
        results.append(r)
        red = stage(r, "reduce-agg")
        rows.append([name, red.get("tasks"), f"{r['seconds'] * 1000:.0f} ms"])
    print(table(["mode", "reduce tasks", "query time"], rows))


def e3_skew(data, reps, results):
    print("\n## E3  Skew join (80% of left rows share one key; process workers x4)\n")
    rows = []
    for name, cfg in {
        "static (no skew handling)": dict(
            adaptive=False, num_partitions=16, broadcast_threshold_bytes=0
        ),
        "adaptive (coalesce + skew split)": dict(adaptive=True, broadcast_threshold_bytes=0),
    }.items():
        r = run_case(
            "pyflow",
            "skew_join",
            data,
            dict(use_processes=True, n_workers=4, scan_split_bytes=1_000_000, **cfg),
            reps,
        )
        results.append(r)
        s = stage(r, "reduce-join")
        share = s["task_cpu_max"] / s["task_cpu_sum"] if s.get("task_cpu_sum") else 0
        rows.append(
            [
                name,
                s.get("tasks"),
                s.get("skew_splits", 0),
                f"{s['task_cpu_max']:.2f}s",
                f"{s['task_cpu_sum']:.2f}s",
                f"{share:.0%}",
                f"{r['seconds']:.2f}s",
            ]
        )
    print(
        table(
            [
                "mode",
                "reduce tasks",
                "skew splits",
                "longest task (CPU)",
                "total task CPU",
                "longest / total",
                "query time (4 workers)",
            ],
            rows,
        )
    )


def e4_memory(data, reps, results):
    print("\n## E4  Memory budget (group-by with 1M distinct keys; process workers x2)\n")
    rows = []
    for name, budget in (
        ("unbounded", None),
        ("budget 128 MB", 128 << 20),
        ("budget 64 MB", 64 << 20),
        ("budget 32 MB", 32 << 20),
        ("budget 16 MB", 16 << 20),
    ):
        cfg = dict(use_processes=True, n_workers=2)
        if budget:
            cfg["memory_budget_bytes"] = budget
        r = run_case("pyflow", "groupby_highcard", data, cfg, reps)
        results.append(r)
        red = stage(r, "reduce-agg")
        rows.append(
            [
                name,
                f"{r['peak_rss_mb']:.0f} MB",
                f"{r['seconds']:.1f}s",
                f"{red.get('disk_shuffle_bytes', 0) / 2**20:.0f} MB",
            ]
        )
    print(table(["mode", "peak RSS (driver+workers)", "time", "shuffle bytes on disk"], rows))


def e5_pruning(data, reps, results):
    print("\n## E5  Column pruning (group-by on 2 of 9 columns; 1 thread)\n")
    rows = []
    for name, on in (("pruning off", False), ("pruning on", True)):
        r = run_case(
            "pyflow",
            "groupby_mean",
            data,
            dict(use_processes=False, n_workers=1, column_pruning=on),
            reps,
        )
        results.append(r)
        rows.append([name, f"{r['seconds']:.2f}s", f"{r['peak_rss_mb']:.0f} MB"])
    print(table(["mode", "time", "peak RSS"], rows))


def e6_scaling(data, reps, results):
    max_cpus = os.cpu_count() or 4
    workers = [w for w in (1, 2, 4, 8) if w <= max_cpus]
    print(f"\n## E6  Multi-core parallel scaling (process workers, {max_cpus} CPUs)\n")
    rows = []
    for case in ("groupby_highcard", "skew_join"):
        base_t = None
        for w in workers:
            cfg = dict(
                use_processes=True,
                n_workers=w,
                scan_split_bytes=2_000_000,
                broadcast_threshold_bytes=0,
            )
            r = run_case("pyflow", case, data, cfg, reps)
            results.append(r)
            if base_t is None:
                base_t = r["seconds"]
            speedup = base_t / r["seconds"] if r["seconds"] > 0 else 0.0
            rows.append(
                [case, w, f"{r['seconds']:.2f}s", f"{speedup:.2f}x", f"{r['peak_rss_mb']:.0f} MB"]
            )
    print(table(["case", "workers", "time", "speedup", "peak RSS"], rows))


def e7_v3_mechanisms(data, reps, results):
    print("\n## E7  v0.3 Mechanisms: Broadcast Join, Predicate Pushdown, Top-N Fusion\n")
    rows = []
    # 1. Broadcast join vs shuffle join
    join_results = []
    for name, thresh in (("shuffle join (broadcast=0)", 0), ("broadcast join (8 MB)", 8 << 20)):
        r = run_case(
            "pyflow",
            "join_groupby",
            data,
            dict(use_processes=True, n_workers=4, broadcast_threshold_bytes=thresh),
            reps,
        )
        results.append(r)
        join_results.append(r)
        rows.append(["join_groupby", name, f"{r['seconds']:.2f}s", f"{r['peak_rss_mb']:.0f} MB"])
    assert_equal_results(*join_results, "shuffle join vs broadcast join")
    # 2. Predicate pushdown
    pushdown_results = []
    for name, pd_on in (("pushdown off", False), ("pushdown on", True)):
        r = run_case(
            "pyflow",
            "join_filter",
            data,
            dict(
                use_processes=True,
                n_workers=4,
                predicate_pushdown=pd_on,
                broadcast_threshold_bytes=0,
            ),
            reps,
        )
        results.append(r)
        pushdown_results.append(r)
        rows.append(["join_filter", name, f"{r['seconds']:.2f}s", f"{r['peak_rss_mb']:.0f} MB"])
    assert_equal_results(*pushdown_results, "predicate pushdown off vs on")
    # 3. Full external sort vs Top-N bounded heap
    sort_results = []
    for name, case in (("full sort", "sort_full"), ("Top-N bounded heap (limit 20)", "sort_topn")):
        r = run_case("pyflow", case, data, dict(use_processes=True, n_workers=4), reps)
        results.append(r)
        sort_results.append(r)
        rows.append(["sort vs topn", name, f"{r['seconds']:.2f}s", f"{r['peak_rss_mb']:.0f} MB"])
    assert_equal_results(*sort_results, "full sort limit vs Top-N")
    print(table(["experiment", "mode", "time", "peak RSS"], rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--experiments", default="all", help="comma list of e1..e7 or 'all'")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "results.json"))
    a = ap.parse_args()
    want = (
        set(a.experiments.split(","))
        if a.experiments != "all"
        else {"e1", "e2", "e3", "e4", "e5", "e6", "e7"}
    )
    results = []
    for name, fn in (
        ("e1", e1_baselines),
        ("e2", e2_coalescing),
        ("e3", e3_skew),
        ("e4", e4_memory),
        ("e5", e5_pruning),
        ("e6", e6_scaling),
        ("e7", e7_v3_mechanisms),
    ):
        if name in want:
            fn(a.data, a.reps, results)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"\nraw results: {a.out}")


if __name__ == "__main__":
    main()
