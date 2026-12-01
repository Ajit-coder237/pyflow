"""End-to-end with real worker processes (spawn): exercises stable hashing,
file-based shuffle that bypasses the driver, and cleanup."""

import os

import pytest

from pyflow import DataFrame, Executor, PyFlowConfig
from helpers import assert_same_rows, make_people, people_csv, ref_groupby, ref_join, write_csv


@pytest.fixture(scope="module")
def eng():
    e = Executor(
        config=PyFlowConfig(
            n_workers=2,
            use_processes=True,
            chunk_size=80,
            scan_split_bytes=3000,
            inline_result_bytes=1,
        )
    )
    yield e
    d = e.shuffle_dir
    e.close()
    assert not os.path.exists(d)  # temp dir removed on close


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("proc"))
    rows = make_people(1200, seed=31, n_keys=23)
    right = [{"k_str": f"key{i}", "w": i} for i in range(23)]
    return (
        rows,
        right,
        people_csv(d, rows),
        write_csv(os.path.join(d, "r.csv"), ["k_str", "w"], [[r["k_str"], r["w"]] for r in right]),
    )


def test_groupby_on_string_keys_across_processes(eng, data):
    """Would silently give wrong answers if workers hashed strings with built-in hash()."""
    rows, _, lp, _ = data
    got = (
        DataFrame.read_csv(lp)
        .groupby("k_str")
        .agg(s=("y", "sum"), n=("*", "count"))
        .collect(engine=eng)
    )
    assert_same_rows(got, ref_groupby(rows, ["k_str"], [("s", "y", "sum"), ("n", "*", "count")]))
    assert len(got) == len({r["k_str"] for r in rows})  # no key split across partitions


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_on_string_keys_across_processes(eng, data, how):
    rows, right, lp, rp = data
    got = (
        DataFrame.read_csv(lp).join(DataFrame.read_csv(rp), on="k_str", how=how).collect(engine=eng)
    )
    assert_same_rows(got, ref_join(rows, right, ["k_str"], how))


def test_shuffle_blocks_bypass_driver(eng, data):
    rows, _, lp, _ = data
    DataFrame.read_csv(lp).groupby("k_str").agg(n=("*", "count")).count(engine=eng)
    st = [s for s in eng.stats if s["kind"] == "reduce-agg"][-1]
    assert st["disk_shuffle_bytes"] > 0  # blocks lived in files
    assert [f for f in os.listdir(eng.shuffle_dir) if f.endswith(".bin")] == []  # and were deleted


def test_pipeline_fusion_chain(eng, data):
    rows, _, lp, _ = data
    df = DataFrame.read_csv(lp)
    out = df.filter(df["y"] > 0).select("id", "y").filter("id % 2 == 0").collect(engine=eng)
    assert_same_rows(
        out,
        [
            {"id": r["id"], "y": r["y"]}
            for r in rows
            if r["y"] is not None and r["y"] > 0 and r["id"] % 2 == 0
        ],
    )
    n_pipeline = [s for s in eng.stats if s["kind"] == "pipeline"]
    assert n_pipeline  # 3 narrow ops ran in ONE stage
    last = n_pipeline[-1]["stage"]
    assert sum(1 for s in eng.stats if s["stage"] == last) == 1


def test_results_correct_when_partitions_live_on_disk(eng, data):
    rows, _, lp, _ = data
    parts = eng.eval(DataFrame.read_csv(lp)._plan)
    assert all(p.paths for p in parts if p.nrows)  # inline_result_bytes=1 => all on disk
    assert_same_rows([r for p in parts for c in p.iter_chunks() for r in c.to_rows()], rows)
    for p in parts:
        p.remove_files()
