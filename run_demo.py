"""End-to-end demo: generate data, run a few queries, show the plan and shuffle stats."""

import csv
import os
import random
import time

from pyflow import DataFrame, Executor, PyFlowConfig


def make_data():
    if os.path.exists("data/employees.csv"):
        return
    os.makedirs("data", exist_ok=True)
    rnd = random.Random(0)
    with open("data/employees.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "age", "department", "salary"])
        for i in range(200_000):
            w.writerow(
                [
                    i,
                    f"user{i}",
                    rnd.randint(18, 70),
                    f"dept_{rnd.randint(0, 9)}",
                    rnd.randint(40_000, 200_000),
                ]
            )
    with open("data/dept.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["department", "city"])
        for i in range(10):
            w.writerow([f"dept_{i}", rnd.choice(["London", "Paris", "Berlin", "Tokyo"])])
    print("generated data/")


def timed(label, fn):
    t0 = time.perf_counter()
    fn()
    print(f"   [{label}: {time.perf_counter() - t0:.2f}s]\n")


def main():
    make_data()
    # memory_budget_bytes makes shuffles spill to disk instead of growing without bound
    cfg = PyFlowConfig(n_workers=3, use_processes=True, memory_budget_bytes=256 << 20)
    with Executor(config=cfg) as eng:
        emp = DataFrame.read_csv("data/employees.csv")
        dept = DataFrame.read_csv("data/dept.csv")

        print("[1] first 5 rows (limit stops scanning early)")
        timed("limit", lambda: emp.show(5, engine=eng))

        print("[2] plan: only the columns the query needs are parsed")
        q = (
            emp.filter(emp["age"] > 40)
            .groupby("department")
            .agg(avg_pay=("salary", "mean"), n=("*", "count"))
        )
        q.explain(engine=eng)
        print()
        timed("groupby", lambda: q.show(engine=eng))

        print("[3] join + aggregate")
        j = emp.join(dept, on="department").groupby("city").agg(avg_pay=("salary", "mean"))
        timed("join", lambda: j.show(engine=eng))

        print("[4] what the adaptive planner did")
        for s in eng.stats:
            if s["kind"].startswith("reduce"):
                print(
                    f"   stage {s['stage']:>2} {s['kind']:<12} buckets={s.get('buckets')} "
                    f"-> reduce tasks={s['tasks']}  shuffle={s.get('shuffle_bytes', 0) / 1e6:.1f} MB "
                    f"skew_splits={s.get('skew_splits', 0)}"
                )


# the 'spawn' start method re-imports this module in every worker: keep the guard
if __name__ == "__main__":
    main()
