"""Reference implementations and data builders for validation tests."""
import csv
import math
import os
import random
import tempfile

import pytest

from pyflow import DataFrame, Executor, PyFlowConfig
from pyflow.aggregations import SUPPORTED


def write_csv(path, header, rows, newline="\n", trailing_newline=True):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator=newline)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])
    if not trailing_newline:
        data = open(path, "rb").read()
        open(path, "wb").write(data.rstrip(b"\r\n"))
    return path


def make_people(n=600, seed=1, n_keys=17):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        rows.append({
            "id": i,
            "k_str": f"key{rnd.randint(0, n_keys - 1)}",
            "k_int": rnd.randint(0, n_keys - 1),
            "x": None if rnd.random() < 0.1 else round(rnd.uniform(-50, 50), 3),
            "y": None if rnd.random() < 0.1 else rnd.randint(-100, 100),
        })
    return rows


def people_csv(tmpdir, rows, name="people.csv"):
    cols = ["id", "k_str", "k_int", "x", "y"]
    return write_csv(os.path.join(tmpdir, name), cols, [[r[c] for c in cols] for r in rows])


# ---------------------- reference semantics ----------------------------
def ref_groupby(rows, keys, specs):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for kt, rs in groups.items():
        row = dict(zip(keys, kt))
        for o, c, fn in specs:
            vals = [1 for _ in rs] if c == "*" else [r[c] for r in rs if r[c] is not None]
            if fn == "count":
                row[o] = len(vals)
            elif not vals:
                row[o] = None
            elif fn == "sum":
                row[o] = sum(vals)
            elif fn == "mean":
                row[o] = sum(vals) / len(vals)
            elif fn == "min":
                row[o] = min(vals)
            elif fn == "max":
                row[o] = max(vals)
        out.append(row)
    return out


def ref_join(left, right, on, how):
    idx = {}
    for j, r in enumerate(right):
        kt = tuple(r[k] for k in on)
        if None not in kt:
            idx.setdefault(kt, []).append((j, r))
    lcols = list(left[0].keys()) if left else []
    rcols = [c for c in right[0].keys() if c not in on] if right else []
    out = []
    matched_r = set()
    for l in left:
        kt = tuple(l[k] for k in on)
        ms = [] if None in kt else idx.get(kt, [])
        if ms:
            for j, m in ms:
                matched_r.add(j)
                row = dict(l)
                for c in rcols:
                    row[c if c not in l else f"{c}_right"] = m[c]
                out.append(row)
        elif how in ("left", "outer"):
            row = dict(l)
            for c in rcols:
                row[c if c not in l else f"{c}_right"] = None
            out.append(row)
    if how in ("right", "outer"):
        for j, r in enumerate(right):
            if j not in matched_r:
                row = {}
                for c in lcols:
                    row[c] = r[c] if c in on else None
                for c in rcols:
                    row[c if c not in lcols else f"{c}_right"] = r[c]
                out.append(row)
    return out


def _key(row):
    return tuple((k, "" if v is None else (round(v, 6) if isinstance(v, float) else v))
                 for k, v in sorted(row.items()))


def assert_same_rows(got, want):
    assert len(got) == len(want), f"row count {len(got)} != {len(want)}"
    g = sorted(got, key=lambda r: str(_key(r)))
    w = sorted(want, key=lambda r: str(_key(r)))
    for a, b in zip(g, w):
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for k in a:
            va, vb = a[k], b[k]
            if va is None or vb is None:
                assert va is None and vb is None, (k, a, b)
            elif isinstance(va, float) or isinstance(vb, float):
                assert math.isclose(va, vb, rel_tol=1e-9, abs_tol=1e-9), (k, a, b)
            else:
                assert va == vb, (k, a, b)


# ---------------------- engine configurations --------------------------
CONFIGS = {
    "threads-adaptive": dict(use_processes=False, adaptive=True, chunk_size=37,
                             scan_split_bytes=700, n_workers=3),
    "threads-static": dict(use_processes=False, adaptive=False, num_partitions=3,
                           chunk_size=50, scan_split_bytes=900, n_workers=2),
    "threads-spill": dict(use_processes=False, adaptive=True, chunk_size=20,
                          scan_split_bytes=500, n_workers=2,
                          memory_budget_bytes=6_000, min_partition_bytes=1,
                          target_partition_bytes=2_000),
}


def make_engine(name_or_kwargs, **over):
    kw = dict(CONFIGS[name_or_kwargs]) if isinstance(name_or_kwargs, str) else dict(name_or_kwargs)
    kw.update(over)
    return Executor(config=PyFlowConfig(**kw))
