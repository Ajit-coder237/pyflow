"""Generate synthetic CSV data for the benchmarks.

employees.csv : id,name,age,department,salary,city,score,active,note   (wide on purpose,
                so column pruning has something to prune)
dept.csv      : department,budget
skew.csv      : id,k,v   where a fraction `--hot` of rows share one hot key
"""

import argparse
import csv
import os
import random

CITIES = ["London", "Paris", "Berlin", "Tokyo", "Delhi", "Lagos", "Lima", "Oslo"]


def employees(path, rows, n_dept=20, seed=42):
    rnd = random.Random(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "age", "department", "salary", "city", "score", "active", "note"])
        for i in range(rows):
            w.writerow(
                [
                    i,
                    f"user{i}",
                    rnd.randint(18, 70),
                    f"dept_{rnd.randint(0, n_dept - 1):02d}",
                    rnd.randint(40_000, 200_000),
                    rnd.choice(CITIES),
                    round(rnd.random() * 100, 3),
                    rnd.choice(["true", "false"]),
                    "note-" + "x" * rnd.randint(5, 25),
                ]
            )


def depts(path, n_dept=20, seed=1):
    rnd = random.Random(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["department", "budget"])
        for i in range(n_dept):
            w.writerow([f"dept_{i:02d}", rnd.randint(10_000, 1_000_000)])


def skew(path, rows, hot=0.8, n_keys=2000, seed=7):
    rnd = random.Random(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "k", "v"])
        for i in range(rows):
            k = "HOT" if rnd.random() < hot else f"k{rnd.randint(0, n_keys - 1)}"
            w.writerow([i, k, rnd.randint(0, 999)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--hot", type=float, default=0.8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    employees(os.path.join(a.out_dir, "employees.csv"), a.rows)
    depts(os.path.join(a.out_dir, "dept.csv"))
    skew(os.path.join(a.out_dir, "skew.csv"), a.rows, a.hot)
    skew_right = os.path.join(a.out_dir, "skew_dim.csv")
    with open(skew_right, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "w"])
        w.writerow(["HOT", 1])
        for i in range(2000):
            w.writerow([f"k{i}", i])
    print(f"wrote data to {a.out_dir}/ ({a.rows} rows)")


if __name__ == "__main__":
    main()
