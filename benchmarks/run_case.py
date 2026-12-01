"""Run ONE benchmark case in this (fresh) process and print a JSON line.

Peak memory = max over time of the summed RSS of this process and all its children
(sampled every 10 ms), so PyFlow worker processes are counted, unlike ru_maxrss.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time

import psutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class PeakRSS:
    def __init__(self):
        self.peak, self._stop = 0, threading.Event()
        self.proc = psutil.Process()

    def _loop(self):
        while not self._stop.is_set():
            try:
                total = self.proc.memory_info().rss
                for c in self.proc.children(recursive=True):
                    try:
                        total += c.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak = max(self.peak, total)
            except psutil.Error:
                pass
            time.sleep(0.01)

    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()


# ----------------------------- cases ------------------------------------
def _pf(engine_kw):
    from pyflow import DataFrame, Executor, PyFlowConfig

    return DataFrame, Executor(config=PyFlowConfig(**engine_kw))


def _result_signature(result):
    if isinstance(result, list):
        rows = sorted(
            json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) for row in result
        )
        payload = json.dumps(rows, separators=(",", ":"))
    else:
        payload = json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run(args):
    d, kw = args.data, json.loads(args.cfg or "{}")
    case, eng_name = args.case, args.engine
    extra = {}
    if eng_name == "pyflow":
        if case == "sort_full":
            kw["predicate_pushdown"] = False
        DataFrame, eng = _pf(kw)
        emp, dept = DataFrame.read_csv(f"{d}/employees.csv"), DataFrame.read_csv(f"{d}/dept.csv")
        skew_l, skew_r = (
            DataFrame.read_csv(f"{d}/skew.csv"),
            DataFrame.read_csv(f"{d}/skew_dim.csv"),
        )
        # warm the worker pool so spawn cost is reported separately from query time
        t0 = time.perf_counter()
        DataFrame.read_csv(f"{d}/dept.csv").count(engine=eng)
        extra["startup_s"] = round(time.perf_counter() - t0, 3)
        queries = {
            "scan_count": lambda: emp.count(engine=eng),
            "filter_count": lambda: emp.filter(emp["age"] > 40).count(engine=eng),
            "groupby_mean": lambda: (
                emp.groupby("department").agg({"salary": "mean"}).collect(engine=eng)
            ),
            "groupby_highcard": lambda: (
                emp.groupby("name").agg(s=("salary", "sum")).count(engine=eng)
            ),
            "join_groupby": lambda: (
                emp.join(dept, on="department")
                .groupby("department")
                .agg(s=("salary", "sum"))
                .collect(engine=eng)
            ),
            "join_filter": lambda: (
                emp.join(dept, on="department").filter(emp["age"] > 60).count(engine=eng)
            ),
            "skew_join": lambda: skew_l.join(skew_r, on="k").count(engine=eng),
            "tiny_groupby": lambda: (
                dept.groupby("department").agg(n=("*", "count")).count(engine=eng)
            ),
            "sort_full": lambda: (
                emp.select("id", "salary")
                .sort(["salary", "id"], ascending=[False, True])
                .limit(20)
                .collect(engine=eng)
            ),
            "sort_topn": lambda: (
                emp.select("id", "salary")
                .sort(["salary", "id"], ascending=[False, True])
                .limit(20)
                .collect(engine=eng)
            ),
        }
        fn = queries[case]
        with PeakRSS() as m:
            t0 = time.perf_counter()
            result = fn()
            dt = time.perf_counter() - t0
        extra["result_signature"] = _result_signature(result)
        st = eng.stats
        extra["stages"] = [
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in s.items()
                if k != "bucket_sizes"
            }
            for s in st
        ]
        eng.close()
    elif eng_name == "pandas":
        import pandas as pd

        with PeakRSS() as m:
            t0 = time.perf_counter()
            if case == "scan_count":
                result = len(pd.read_csv(f"{d}/employees.csv"))
            elif case == "filter_count":
                df = pd.read_csv(f"{d}/employees.csv")
                result = (df["age"] > 40).sum()
            elif case == "groupby_mean":
                result = pd.read_csv(f"{d}/employees.csv").groupby("department")["salary"].mean()
            elif case == "groupby_highcard":
                result = len(pd.read_csv(f"{d}/employees.csv").groupby("name")["salary"].sum())
            elif case == "join_groupby":
                e = pd.read_csv(f"{d}/employees.csv")
                dp = pd.read_csv(f"{d}/dept.csv")
                result = e.merge(dp, on="department").groupby("department")["salary"].sum()
            elif case == "skew_join":
                result = len(
                    pd.read_csv(f"{d}/skew.csv").merge(pd.read_csv(f"{d}/skew_dim.csv"), on="k")
                )
            elif case == "tiny_groupby":
                result = len(pd.read_csv(f"{d}/dept.csv").groupby("department").size())
            dt = time.perf_counter() - t0
        extra["result_signature"] = _result_signature(result)
    elif eng_name == "duckdb":
        import duckdb

        con = duckdb.connect()
        sql = {
            "scan_count": f"select count(*) from read_csv_auto('{d}/employees.csv')",
            "filter_count": f"select count(*) from read_csv_auto('{d}/employees.csv') where age>40",
            "groupby_mean": f"select department, avg(salary) from read_csv_auto('{d}/employees.csv') group by 1",
            "groupby_highcard": f"select count(*) from (select name, sum(salary) from read_csv_auto('{d}/employees.csv') group by 1)",
            "join_groupby": f"select e.department, sum(salary) from read_csv_auto('{d}/employees.csv') e join read_csv_auto('{d}/dept.csv') d using(department) group by 1",
            "skew_join": f"select count(*) from read_csv_auto('{d}/skew.csv') a join read_csv_auto('{d}/skew_dim.csv') b using(k)",
            "tiny_groupby": f"select count(*) from (select department, count(*) from read_csv_auto('{d}/dept.csv') group by 1)",
        }[case]
        with PeakRSS() as m:
            t0 = time.perf_counter()
            result = con.execute(sql).fetchall()
            dt = time.perf_counter() - t0
        extra["result_signature"] = _result_signature(result)
    else:
        raise SystemExit(f"unknown engine {eng_name}")
    print(
        json.dumps(
            {
                "engine": eng_name,
                "case": case,
                "cfg": kw,
                "seconds": round(dt, 4),
                "peak_rss_mb": round(m.peak / 2**20, 1),
                **extra,
            }
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--cfg", default="")
    run(ap.parse_args())
