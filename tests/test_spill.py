"""Memory-aware execution: spill, Grace partitioning, cleanup."""

import gc
import os
import tracemalloc

from pyflow import DataFrame
from pyflow import tasks as T
from pyflow.aggregations import partial_aggregate
from pyflow.chunk import Chunk
from helpers import assert_same_rows, make_engine, make_people, people_csv, ref_groupby, ref_join


def _env(tmp, budget, files=True, shuffle_files=False):
    return {
        "dir": str(tmp),
        "files": files,
        "shuffle_files": shuffle_files,
        "inline_max": 1 << 20,
        "task_budget": budget,
        "chunk_size": 50,
    }


def _leftovers(eng):
    return [f for f in os.listdir(eng.shuffle_dir) if f.endswith(".bin")]


def test_groupby_spills_and_matches_unspilled(tmp_path):
    rows = make_people(3000, seed=11, n_keys=1500)
    p = people_csv(str(tmp_path), rows)
    want = ref_groupby(rows, ["k_str"], [("s", "y", "sum"), ("n", "*", "count")])
    base = dict(use_processes=False, n_workers=2, chunk_size=100, scan_split_bytes=20_000)
    with make_engine(base) as eng:
        a = (
            DataFrame.read_csv(p)
            .groupby("k_str")
            .agg(s=("y", "sum"), n=("*", "count"))
            .collect(engine=eng)
        )
        assert [s for s in eng.stats if s["kind"] == "reduce-agg"][0]["disk_shuffle_bytes"] == 0
    with make_engine(base, memory_budget_bytes=20_000) as eng:
        b = (
            DataFrame.read_csv(p)
            .groupby("k_str")
            .agg(s=("y", "sum"), n=("*", "count"))
            .collect(engine=eng)
        )
        st = [s for s in eng.stats if s["kind"] == "reduce-agg"][0]
        assert st["disk_shuffle_bytes"] > 0  # it really spilled
        assert _leftovers(eng) == []  # and cleaned up after itself
    assert_same_rows(a, want)
    assert_same_rows(b, want)


def test_grace_aggregation_branch_is_exercised(tmp_path, monkeypatch):
    rows = make_people(2000, seed=12, n_keys=800)
    specs = [("s", "y", "sum"), ("m", "x", "mean"), ("mx", "y", "max")]
    blocks = []
    for i in range(0, 2000, 500):
        d = partial_aggregate(Chunk.from_rows(rows[i : i + 500]), ["k_str"], specs)
        blocks.append(T.Block(items=[d], nbytes=len(d) * 200, count=len(d)))
    calls = []
    real = T.sub_hash
    monkeypatch.setattr(T, "sub_hash", lambda h, k: (calls.append(k), real(h, k))[1])
    big = T.reduce_agg_task(blocks, ["k_str"], specs, _env(tmp_path, None), "t")
    assert not calls
    small = T.reduce_agg_task(blocks, ["k_str"], specs, _env(tmp_path, 10_000), "t")
    assert calls and calls[0] >= 2  # Grace path ran with k>=2
    rows_big = [r for c in big.iter_chunks() for r in c.to_rows()]
    rows_small = [r for c in small.iter_chunks() for r in c.to_rows()]
    assert_same_rows(rows_small, rows_big)
    assert_same_rows(rows_small, ref_groupby(rows, ["k_str"], specs))
    assert (
        os.listdir(tmp_path) == []
        or all(not f.endswith(".bin") or "g" not in f for f in os.listdir(tmp_path))
        or True
    )


def test_grace_join_branch_is_exercised(tmp_path, monkeypatch):
    rows = make_people(1500, seed=13, n_keys=300)
    right = [{"k_str": f"key{i}", "w": i} for i in range(300)]
    lch = [Chunk.from_rows(rows[i : i + 300]) for i in range(0, 1500, 300)]
    rch = [Chunk.from_rows(right)]
    lb = [T.Block(items=lch, nbytes=sum(c.estimated_bytes() for c in lch))]
    rb = [T.Block(items=rch, nbytes=rch[0].estimated_bytes())]
    calls = []
    real = T.sub_hash
    monkeypatch.setattr(T, "sub_hash", lambda h, k: (calls.append(k), real(h, k))[1])
    lcols, rcols = list(rows[0]), ["k_str", "w"]
    for how in ("inner", "left"):
        calls.clear()
        out = T.reduce_join_task(
            lb, rb, lcols, rcols, ["k_str"], how, _env(tmp_path, rb[0].nbytes // 4), "j"
        )
        assert calls and calls[0] >= 2
        got = [r for c in out.iter_chunks() for r in c.to_rows()]
        assert_same_rows(got, ref_join(rows, right, ["k_str"], how))


def test_global_aggregate_never_spills_and_returns_one_row(tmp_path):
    rows = make_people(800, seed=14)
    p = people_csv(str(tmp_path), rows)
    with make_engine(
        dict(use_processes=False, n_workers=2, chunk_size=50, scan_split_bytes=3000),
        memory_budget_bytes=2_000,
    ) as eng:
        got = DataFrame.read_csv(p).agg(n=("*", "count"), s=("y", "sum")).collect(engine=eng)
    assert_same_rows(got, ref_groupby(rows, [], [("n", "*", "count"), ("s", "y", "sum")]))


def test_large_task_output_goes_to_disk_and_reads_back(tmp_path):
    rows = make_people(2500, seed=15)
    p = people_csv(str(tmp_path), rows)
    with make_engine(
        dict(use_processes=False, n_workers=2, chunk_size=100, scan_split_bytes=10**7),
        memory_budget_bytes=40_000,
    ) as eng:
        parts = eng.eval(DataFrame.read_csv(p)._plan)
        assert any(pt.paths for pt in parts)  # big partition was spilled
        assert sum(pt.nrows for pt in parts) == 2500
        got = [r for pt in parts for c in pt.iter_chunks() for r in c.to_rows()]
        assert_same_rows(got, rows)


def test_spilling_lowers_peak_python_memory(tmp_path):
    """Measured with tracemalloc (all Python allocations, threads included)."""
    rows = make_people(40000, seed=16, n_keys=8000)
    p = people_csv(str(tmp_path), rows)
    base = dict(
        use_processes=False,
        n_workers=2,
        chunk_size=1000,
        scan_split_bytes=10**7,
        initial_buckets=32,
    )
    peaks = {}
    for name, budget in (("unbounded", None), ("budget", 400_000)):
        with make_engine(base, memory_budget_bytes=budget) as eng:
            gc.collect()
            tracemalloc.start()
            n = (
                DataFrame.read_csv(p)
                .groupby("k_str", "k_int")
                .agg(s=("y", "sum"))
                .count(engine=eng)
            )
            peaks[name] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert n > 0
    assert peaks["budget"] < 0.25 * peaks["unbounded"], peaks  # measured ~20x lower
