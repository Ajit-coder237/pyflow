"""S1.0 performance benchmark suite.

Runs 10 representative workloads in isolated subprocesses (clean RSS per run),
verifies output equivalence against pandas (when installed) and between PyFlow
configurations, and reports median wall time and peak aggregate process-tree RSS
over ``--reps`` measured runs after ``--warmup`` warm-up runs.

Usage:
  python benchmarks/bench_s1_performance.py --data path/to/data --reps 5 --warmup 1
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

WORKLOADS = [
    "scan_count",
    "filter_count",
    "projection",
    "groupby_lowcard",
    "groupby_highcard",
    "groupby_composite",
    "join_groupby",
    "skew_agg",
    "sort_topn",
    "groupby_spill",
]


def _canonical_signature(result) -> str:
    if isinstance(result, list):
        rows = sorted(
            json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) for row in result
        )
        payload = json.dumps(rows, separators=(",", ":"))
    else:
        payload = json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_single(
    engine: str, case: str, data: str, cfg: dict | None, pyflow_path: str = ROOT
) -> dict:
    from run_case import PeakRSS

    if engine == "pyflow":
        # run_case adds the working tree to sys.path; put the requested source
        # tree back first so baseline and optimized runs cannot import each other.
        sys.path.insert(0, os.path.abspath(pyflow_path))
        import pyflow
        from pyflow import DataFrame, Executor, PyFlowConfig

        kw = dict(cfg or {})
        eng = Executor(config=PyFlowConfig(**kw))
        emp = DataFrame.read_csv(os.path.join(data, "employees.csv"))
        dept = DataFrame.read_csv(os.path.join(data, "dept.csv"))
        skew_df = DataFrame.read_csv(os.path.join(data, "skew.csv"))

        # Warm worker pool so pool spawn cost is separated from query execution.
        t_boot = time.perf_counter()
        dept.count(engine=eng)
        startup_s = round(time.perf_counter() - t_boot, 4)

        queries = {
            "scan_count": lambda: emp.count(engine=eng),
            "filter_count": lambda: emp.filter(emp["age"] > 40).count(engine=eng),
            "projection": lambda: emp.select("id", "department", "salary").collect(engine=eng),
            "groupby_lowcard": lambda: (
                emp.groupby("department").agg(avg_sal=("salary", "mean")).collect(engine=eng)
            ),
            "groupby_highcard": lambda: (
                emp.groupby("name").agg(s=("salary", "sum")).collect(engine=eng)
            ),
            "groupby_composite": lambda: (
                emp.groupby("department", "city").agg(s=("salary", "sum")).collect(engine=eng)
            ),
            "join_groupby": lambda: (
                emp.join(dept, on="department")
                .groupby("department")
                .agg(s=("salary", "sum"))
                .collect(engine=eng)
            ),
            "skew_agg": lambda: (
                skew_df.groupby("k").agg(s=("v", "sum"), n=("*", "count")).collect(engine=eng)
            ),
            "sort_topn": lambda: (
                emp.select("id", "salary")
                .sort(["salary", "id"], ascending=[False, True])
                .limit(20)
                .collect(engine=eng)
            ),
            "groupby_spill": lambda: (
                emp.groupby("name").agg(s=("salary", "sum")).collect(engine=eng)
            ),
        }
        fn = queries[case]
        with PeakRSS() as mem:
            t0 = time.perf_counter()
            result = fn()
            dt = time.perf_counter() - t0
        stages = [
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in s.items()
                if k != "bucket_sizes"
            }
            for s in eng.stats
        ]
        eng.close()
        return {
            "engine": engine,
            "case": case,
            "seconds": round(dt, 4),
            "peak_rss_mb": round(mem.peak / (1 << 20), 1),
            "startup_s": startup_s,
            "result_signature": _canonical_signature(result),
            "pyflow_module": os.path.realpath(pyflow.__file__),
            "stages": stages,
        }

    if engine == "pandas":
        import pandas as pd

        with PeakRSS() as mem:
            t0 = time.perf_counter()
            if case == "scan_count":
                result = len(pd.read_csv(os.path.join(data, "employees.csv")))
            elif case == "filter_count":
                df = pd.read_csv(os.path.join(data, "employees.csv"))
                result = int((df["age"] > 40).sum())
            elif case == "projection":
                projected = pd.read_csv(
                    os.path.join(data, "employees.csv"),
                    usecols=["id", "department", "salary"],
                )
                result = [
                    {"id": int(r["id"]), "department": r["department"], "salary": int(r["salary"])}
                    for r in projected.to_dict("records")
                ]
            elif case == "groupby_lowcard":
                df = pd.read_csv(os.path.join(data, "employees.csv"))
                g = df.groupby("department", as_index=False)["salary"].mean()
                result = [
                    {"department": r["department"], "avg_sal": float(r["salary"])}
                    for r in g.to_dict("records")
                ]
            elif case in ("groupby_highcard", "groupby_spill"):
                df = pd.read_csv(os.path.join(data, "employees.csv"))
                grouped = df.groupby("name", as_index=False)["salary"].sum()
                result = [
                    {"name": r["name"], "s": int(r["salary"])} for r in grouped.to_dict("records")
                ]
            elif case == "groupby_composite":
                df = pd.read_csv(os.path.join(data, "employees.csv"))
                g = df.groupby(["department", "city"], as_index=False)["salary"].sum()
                result = [
                    {
                        "department": r["department"],
                        "city": r["city"],
                        "s": int(r["salary"]),
                    }
                    for r in g.to_dict("records")
                ]
            elif case == "join_groupby":
                e = pd.read_csv(os.path.join(data, "employees.csv"))
                d = pd.read_csv(os.path.join(data, "dept.csv"))
                g = (
                    e.merge(d, on="department")
                    .groupby("department", as_index=False)["salary"]
                    .sum()
                )
                result = [
                    {"department": r["department"], "s": int(r["salary"])}
                    for r in g.to_dict("records")
                ]
            elif case == "skew_agg":
                s = pd.read_csv(os.path.join(data, "skew.csv"))
                grouped = s.groupby("k", as_index=False).agg(s=("v", "sum"), n=("v", "size"))
                result = [
                    {"k": r["k"], "s": int(r["s"]), "n": int(r["n"])}
                    for r in grouped.to_dict("records")
                ]
            elif case == "sort_topn":
                df = pd.read_csv(os.path.join(data, "employees.csv"), usecols=["id", "salary"])
                top = df.sort_values(["salary", "id"], ascending=[False, True]).head(20)
                result = [
                    {"id": int(r["id"]), "salary": int(r["salary"])} for r in top.to_dict("records")
                ]
            else:
                raise SystemExit(f"Unsupported pandas case: {case}")
            dt = time.perf_counter() - t0
        return {
            "engine": engine,
            "case": case,
            "seconds": round(dt, 4),
            "peak_rss_mb": round(mem.peak / (1 << 20), 1),
            "result_signature": _canonical_signature(result),
        }

    if engine == "duckdb":
        import duckdb

        con = duckdb.connect()
        emp_p = os.path.join(data, "employees.csv").replace("\\", "/")
        dept_p = os.path.join(data, "dept.csv").replace("\\", "/")
        skew_p = os.path.join(data, "skew.csv").replace("\\", "/")
        sql = {
            "scan_count": f"SELECT count(*) FROM read_csv_auto('{emp_p}')",
            "filter_count": f"SELECT count(*) FROM read_csv_auto('{emp_p}') WHERE age > 40",
            "projection": f"SELECT id, department, salary FROM read_csv_auto('{emp_p}')",
            "groupby_lowcard": f"SELECT department, avg(salary) AS avg_sal FROM read_csv_auto('{emp_p}') GROUP BY 1",
            "groupby_highcard": f"SELECT name, sum(salary) AS s FROM read_csv_auto('{emp_p}') GROUP BY 1",
            "groupby_composite": f"SELECT department, city, sum(salary) AS s FROM read_csv_auto('{emp_p}') GROUP BY 1, 2",
            "join_groupby": f"SELECT e.department, sum(salary) AS s FROM read_csv_auto('{emp_p}') e JOIN read_csv_auto('{dept_p}') d USING(department) GROUP BY 1",
            "skew_agg": f"SELECT k, sum(v) AS s, count(*) AS n FROM read_csv_auto('{skew_p}') GROUP BY 1",
            "sort_topn": f"SELECT id, salary FROM read_csv_auto('{emp_p}') ORDER BY salary DESC, id ASC LIMIT 20",
        }.get(case)
        if sql is None:
            raise SystemExit(f"Unsupported duckdb case: {case}")
        with PeakRSS() as mem:
            t0 = time.perf_counter()
            res = con.execute(sql).fetchall()
            dt = time.perf_counter() - t0
        if case in ("scan_count", "filter_count"):
            res = int(res[0][0])
        elif case == "projection":
            res = [{"id": int(row[0]), "department": row[1], "salary": int(row[2])} for row in res]
        elif case == "groupby_highcard":
            res = [{"name": row[0], "s": int(row[1])} for row in res]
        elif case == "skew_agg":
            res = [{"k": row[0], "s": int(row[1]), "n": int(row[2])} for row in res]
        return {
            "engine": engine,
            "case": case,
            "seconds": round(dt, 4),
            "peak_rss_mb": round(mem.peak / (1 << 20), 1),
            "result_signature": _canonical_signature(res),
        }

    raise SystemExit(f"Unknown engine: {engine}")


def _spawn_case(engine: str, case: str, data: str, cfg: dict | None, pyflow_path: str) -> dict:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--single",
        "--engine",
        engine,
        "--case",
        case,
        "--data",
        data,
        "--pyflow-path",
        pyflow_path,
    ]
    if cfg:
        cmd += ["--cfg", json.dumps(cfg)]
    out = subprocess.check_output(cmd, text=True)
    result = json.loads(out.strip().splitlines()[-1])
    if engine == "pyflow":
        expected = os.path.normcase(
            os.path.realpath(os.path.join(pyflow_path, "pyflow", "__init__.py"))
        )
        actual = os.path.normcase(result.get("pyflow_module", ""))
        if actual != expected:
            raise AssertionError(f"Imported PyFlow from {actual!r}, expected {expected!r}")
    return result


def _summarize_runs(engine: str, case: str, runs: list[dict]) -> dict:
    sigs = {r["result_signature"] for r in runs}
    if len(sigs) != 1:
        raise AssertionError(f"Non-deterministic signature for {engine}/{case}: {sigs}")
    med_s = statistics.median(r["seconds"] for r in runs)
    med_rss = statistics.median(r["peak_rss_mb"] for r in runs)
    best = sorted(runs, key=lambda r: r["seconds"])[len(runs) // 2].copy()
    best["seconds"] = round(med_s, 4)
    best["peak_rss_mb"] = round(med_rss, 1)
    best["all_seconds"] = [r["seconds"] for r in runs]
    return best


def _bench_case(
    engine: str, case: str, data: str, cfg: dict | None, reps: int, warmup: int, pyflow_path: str
) -> dict:
    for _ in range(warmup):
        _spawn_case(engine, case, data, cfg, pyflow_path)
    runs = [_spawn_case(engine, case, data, cfg, pyflow_path) for _ in range(reps)]
    return _summarize_runs(engine, case, runs)


def _bench_pair(
    case: str,
    data: str,
    cfg: dict | None,
    reps: int,
    warmup: int,
    optimized_path: str,
    baseline_path: str,
) -> tuple[dict, dict]:
    # Warm both trees, then alternate execution order to reduce cache/order bias.
    for _ in range(warmup):
        _spawn_case("pyflow", case, data, cfg, baseline_path)
        _spawn_case("pyflow", case, data, cfg, optimized_path)

    baseline_runs, optimized_runs = [], []
    for i in range(reps):
        if i % 2 == 0:
            baseline_runs.append(_spawn_case("pyflow", case, data, cfg, baseline_path))
            optimized_runs.append(_spawn_case("pyflow", case, data, cfg, optimized_path))
        else:
            optimized_runs.append(_spawn_case("pyflow", case, data, cfg, optimized_path))
            baseline_runs.append(_spawn_case("pyflow", case, data, cfg, baseline_path))
    return (
        _summarize_runs("pyflow", case, baseline_runs),
        _summarize_runs("pyflow", case, optimized_runs),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--baseline-path", default="")
    ap.add_argument(
        "--cases",
        default="",
        help="Comma-separated workload names; defaults to the full suite",
    )
    ap.add_argument("--out", default="")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--engine", default="pyflow")
    ap.add_argument("--case", default="")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--pyflow-path", default=ROOT)
    args = ap.parse_args()

    if args.single:
        cfg = json.loads(args.cfg) if args.cfg else None
        print(json.dumps(_run_single(args.engine, args.case, args.data, cfg, args.pyflow_path)))
        return

    workloads = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else WORKLOADS
    unknown = sorted(set(workloads) - set(WORKLOADS))
    if unknown:
        raise SystemExit(f"Unknown workload(s): {', '.join(unknown)}")

    env_info = {
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "reps": args.reps,
        "warmup": args.warmup,
        "optimized_path": os.path.realpath(ROOT),
        "baseline_path": os.path.realpath(args.baseline_path) if args.baseline_path else None,
        "data_path": os.path.realpath(args.data),
    }
    print("Environment:", json.dumps(env_info))

    records = []
    rows = []
    for case in workloads:
        cfg = {"use_processes": False, "n_workers": 1}
        if case == "groupby_spill":
            # Process workers enable file-backed shuffle, so the memory budget
            # exercises the actual spill path rather than only an in-memory run.
            cfg.update(use_processes=True, n_workers=2, memory_budget_bytes=8 << 20)

        base_str = "n/a"
        if args.baseline_path:
            base, opt = _bench_pair(
                case,
                args.data,
                cfg,
                args.reps,
                args.warmup,
                ROOT,
                args.baseline_path,
            )
            records.append({"label": "pyflow_base", **base})
            records.append({"label": "pyflow_opt", **opt})
            if opt["result_signature"] != base["result_signature"]:
                raise AssertionError(f"Output mismatch between baseline and optimized on {case}")
            spd = base["seconds"] / opt["seconds"] if opt["seconds"] > 0 else 0.0
            base_str = f"{base['seconds']:.3f}s / {base['peak_rss_mb']:.0f}MB"
            spd_str = f"{spd:.2f}x"
        else:
            opt = _bench_case("pyflow", case, args.data, cfg, args.reps, args.warmup, ROOT)
            records.append({"label": "pyflow_opt", **opt})
            spd_str = "n/a"

        pd_str = "n/a"
        try:
            pd_res = _bench_case("pandas", case, args.data, None, args.reps, args.warmup, ROOT)
            records.append({"label": "pandas", **pd_res})
            if pd_res["result_signature"] != opt["result_signature"]:
                raise AssertionError(f"Output mismatch between PyFlow and pandas on {case}")
            pd_str = f"{pd_res['seconds']:.3f}s / {pd_res['peak_rss_mb']:.0f}MB"
        except subprocess.CalledProcessError:
            pass

        duck_str = "n/a"
        if case != "groupby_spill" and importlib.util.find_spec("duckdb") is not None:
            dk_res = _bench_case("duckdb", case, args.data, None, args.reps, args.warmup, ROOT)
            records.append({"label": "duckdb", **dk_res})
            duck_str = f"{dk_res['seconds']:.3f}s / {dk_res['peak_rss_mb']:.0f}MB"

        rows.append(
            [
                case,
                base_str,
                f"{opt['seconds']:.3f}s / {opt['peak_rss_mb']:.0f}MB",
                spd_str,
                pd_str,
                duck_str,
            ]
        )

    headers = ["workload", "baseline", "optimized", "speedup", "pandas", "duckdb"]
    print("\n| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"environment": env_info, "records": records}, f, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
