"""S1.0 correctness and regression tests for columnar aggregation, shuffle, and I/O."""

import pytest

from pyflow import DataFrame
from pyflow import tasks as T
from pyflow.aggregations import AggTable, finalize, partial_aggregate
from pyflow.chunk import Chunk
from helpers import assert_same_rows, make_engine, make_people, people_csv, ref_groupby, write_csv


def _agg_table_collect(chunks, keys, specs):
    tbl = AggTable(keys, specs)
    for ch in chunks:
        tbl.fold_chunk(ch)
    cols = tbl.finalized_columns()
    n = tbl.n_groups if (tbl.n_groups > 0 or keys) else 1
    return list(Chunk(cols, n).to_rows())


def test_agg_table_equivalence_all_functions_and_nulls(tmp_path):
    rows = make_people(800, seed=101, n_keys=25)
    # Inject explicit NULL grouping keys, all-NULL value group, and duplicate keys.
    rows.extend(
        [
            {"id": 9001, "k_str": None, "k_int": 1, "x": 10.5, "y": 5},
            {"id": 9002, "k_str": None, "k_int": 1, "x": None, "y": 15},
            {"id": 9003, "k_str": "all_null", "k_int": 2, "x": None, "y": None},
            {"id": 9004, "k_str": "all_null", "k_int": 2, "x": None, "y": None},
        ]
    )
    p = people_csv(str(tmp_path), rows)
    specs = [
        ("s", "y", "sum"),
        ("m", "x", "mean"),
        ("mn", "y", "min"),
        ("mx", "x", "max"),
        ("c_val", "x", "count"),
        ("c_all", "*", "count"),
        ("s_star", "*", "sum"),
        ("m_star", "*", "mean"),
        ("mn_star", "*", "min"),
        ("mx_star", "*", "max"),
    ]
    for keys in ([], ["k_str"], ["k_str", "k_int"]):
        want = ref_groupby(rows, keys, specs)
        chunks = [Chunk.from_rows(rows[i : i + 175]) for i in range(0, len(rows), 175)]
        assert_same_rows(_agg_table_collect(chunks, keys, specs), want)
        with make_engine({"use_processes": False, "n_workers": 2}) as eng:
            df = DataFrame.read_csv(p)
            got = (
                df.agg(
                    s=("y", "sum"),
                    m=("x", "mean"),
                    mn=("y", "min"),
                    mx=("x", "max"),
                    c_val=("x", "count"),
                    c_all=("*", "count"),
                    s_star=("*", "sum"),
                    m_star=("*", "mean"),
                    mn_star=("*", "min"),
                    mx_star=("*", "max"),
                ).collect(engine=eng)
                if not keys
                else df.groupby(*keys)
                .agg(
                    s=("y", "sum"),
                    m=("x", "mean"),
                    mn=("y", "min"),
                    mx=("x", "max"),
                    c_val=("x", "count"),
                    c_all=("*", "count"),
                    s_star=("*", "sum"),
                    m_star=("*", "mean"),
                    mn_star=("*", "min"),
                    mx_star=("*", "max"),
                )
                .collect(engine=eng)
            )
        assert_same_rows(got, want)


def test_sum_preserves_legacy_python_numeric_promotion():
    chunk = Chunk({"k": ["only"], "v": [True]}, 1)
    specs = [("s", "v", "sum")]
    legacy = partial_aggregate(chunk, ["k"], specs)
    expected = finalize(legacy[("only",)][0], "sum")

    table = AggTable(["k"], specs)
    table.fold_chunk(chunk)
    got = table.finalized_columns()["s"][0]

    assert got == expected == 1
    assert type(got) is int


def test_empty_dataset_all_aggs(tmp_path):
    p = write_csv(str(tmp_path / "empty.csv"), ["k", "v"], [])
    with make_engine({"use_processes": False, "n_workers": 2}) as eng:
        df = DataFrame.read_csv(p)
        assert df.groupby("k").agg(s=("v", "sum"), c=("*", "count")).collect(engine=eng) == []
        g = df.agg(
            s=("v", "sum"),
            m=("v", "mean"),
            mn=("v", "min"),
            mx=("v", "max"),
            c=("*", "count"),
        ).collect(engine=eng)
        assert g == [{"s": None, "m": None, "mn": None, "mx": None, "c": 0}]


@pytest.mark.parametrize("use_processes", [False, True])
def test_large_cardinality_and_skew_thread_and_process(tmp_path, use_processes):
    n = 25_000
    rows = [
        [
            i,
            "HOT" if i % 5 == 0 else f"k_{i}",
            i % 10,
            float(i % 100),
            i % 1000,
        ]
        for i in range(n)
    ]
    p = write_csv(str(tmp_path / "large.csv"), ["id", "k_str", "k_int", "x", "y"], rows)
    cfg = {
        "use_processes": use_processes,
        "n_workers": 2,
        "chunk_size": 2500,
        "scan_split_bytes": 200_000,
    }
    with make_engine(cfg) as eng:
        df = DataFrame.read_csv(p)
        res = df.groupby("k_str").agg(s=("y", "sum")).collect(engine=eng)
        # 5000 rows share "HOT", remaining 20000 rows are unique keys
        assert len(res) == 20_001
        hot_row = next(r for r in res if r["k_str"] == "HOT")
        expected_hot = sum((i % 1000) for i in range(0, n, 5))
        assert hot_row["s"] == expected_hot


def test_near_unique_sum_star_preserves_pseudo_column_semantics(tmp_path):
    n = 2048
    p = write_csv(
        str(tmp_path / "star_sum.csv"),
        ["id", "k"],
        [[i, f"user_{i}"] for i in range(n)],
    )
    with make_engine({"use_processes": False, "n_workers": 2}) as eng:
        got = DataFrame.read_csv(p).groupby("k").agg(total=("*", "sum")).collect(engine=eng)
    assert len(got) == n
    assert all(row["total"] == 1 for row in got)


def test_memory_budget_spill_and_legacy_equivalence(tmp_path):
    rows = make_people(4000, seed=77, n_keys=2000)
    p = people_csv(str(tmp_path), rows)
    specs = [("s", "y", "sum"), ("m", "x", "mean"), ("c", "*", "count")]
    want = ref_groupby(rows, ["k_str"], specs)

    # Compare baseline partial_aggregate blocks against columnar AggTable + spill.
    blocks = []
    for i in range(0, len(rows), 500):
        d = partial_aggregate(Chunk.from_rows(rows[i : i + 500]), ["k_str"], specs)
        blocks.append(T.Block(items=[d], nbytes=len(d) * 200, count=len(d)))
    legacy_out = T.reduce_agg_task(
        blocks,
        ["k_str"],
        specs,
        {
            "dir": str(tmp_path),
            "files": True,
            "shuffle_files": False,
            "inline_max": 1 << 20,
            "task_budget": 15_000,
            "chunk_size": 200,
        },
        "legacy",
    )
    legacy_rows = [r for c in legacy_out.iter_chunks() for r in c.to_rows()]
    assert_same_rows(legacy_rows, want)

    with make_engine(
        {"use_processes": False, "n_workers": 2, "chunk_size": 200, "memory_budget_bytes": 25_000}
    ) as eng:
        got = (
            DataFrame.read_csv(p)
            .groupby("k_str")
            .agg(s=("y", "sum"), m=("x", "mean"), c=("*", "count"))
            .collect(engine=eng)
        )
        st = [s for s in eng.stats if s["kind"] == "reduce-agg"][0]
        assert st["disk_shuffle_bytes"] > 0
    assert_same_rows(got, want)


def test_near_unique_single_key_sum_adaptive_path(tmp_path):
    n = 4096
    rows = [[i, f"user_{i}", None if i % 19 == 0 else i % 17] for i in range(n)]
    # Exercise duplicate keys across chunks and groups whose values are all NULL.
    rows.extend([[n, "user_0", 7], [n + 1, "user_19", None]])
    p = write_csv(str(tmp_path / "near_unique.csv"), ["id", "k", "v"], rows)
    expected = {f"user_{i}": (None if i % 19 == 0 else i % 17) for i in range(n)}
    expected["user_0"] = 7

    for cfg in (
        {"use_processes": False, "n_workers": 2},
        {"use_processes": False, "n_workers": 2, "memory_budget_bytes": 50_000},
    ):
        with make_engine(cfg) as eng:
            got = DataFrame.read_csv(p).groupby("k").agg(s=("v", "sum")).collect(engine=eng)
            if "memory_budget_bytes" in cfg:
                spill = [s for s in eng.stats if s["kind"] == "reduce-agg"][0]
                assert spill["disk_shuffle_bytes"] > 0
        assert len(got) == n
        assert {row["k"]: row["s"] for row in got} == expected


@pytest.mark.parametrize(("files", "budget"), [(False, None), (True, 50)])
def test_reduce_mixed_legacy_and_columnar_batches(tmp_path, files, budget):
    keys = ["k"]
    specs = [("total", "value", "sum")]
    legacy = partial_aggregate(Chunk({"k": ["shared"], "value": [1]}, 1), keys, specs)
    table = AggTable(keys, specs)
    table.fold_chunk(Chunk({"k": ["shared"], "value": [2]}, 1))
    columnar = (table.key_cols, table.state_cols)
    block = T.Block(items=[legacy, columnar], nbytes=100, count=2)
    env = {
        "files": files,
        "shuffle_files": False,
        "task_budget": budget,
        "chunk_size": 10,
        "dir": str(tmp_path),
    }

    part = T.reduce_agg_task([block], keys, specs, env, "mixed-batches", 0)
    rows = [row for chunk in part.iter_chunks() for row in chunk.to_rows()]
    assert rows == [{"k": "shared", "total": 3}]
