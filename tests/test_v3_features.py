"""Tests for PyFlow v0.3 features:
- Logical optimizer (predicate pushdown, Top-N fusion, project folding)
- Adaptive broadcast hash join (inner/left, swap, fallback to shuffle)
- Right & full outer joins (including NULL keys and Grace spill)
- Distinct / drop_duplicates (threads, processes, memory budget)
- Budgeted external merge sort & bounded-heap Top-N
- Intra-block skew splitting & PyFlowConfig validation
"""

import pytest

from pyflow import DataFrame, PyFlowConfig
from pyflow.executor import split_block_chunks
from pyflow.optimizer import optimize
from pyflow.plan import Filter, Join, Project, TopN
from pyflow.tasks import Block, Chunk

from helpers import assert_same_rows, make_engine, make_people, people_csv, ref_join, write_csv


# ---------------- Config validation ----------------
def test_config_validation():
    with pytest.raises(ValueError):
        PyFlowConfig(n_workers=0)
    with pytest.raises(ValueError):
        PyFlowConfig(chunk_size=0)
    with pytest.raises(ValueError):
        PyFlowConfig(skew_factor=1.0)
    with pytest.raises(ValueError):
        PyFlowConfig(broadcast_threshold_bytes=-1)
    with pytest.raises(ValueError):
        PyFlowConfig(memory_budget_bytes=0)


# ---------------- Logical optimizer ----------------
def test_optimizer_predicate_pushdown_below_join_and_project(tmp_path):
    lp = write_csv(str(tmp_path / "l.csv"), ["id", "k", "y"], [[1, "a", 10], [2, "b", 20]])
    rp = write_csv(str(tmp_path / "r.csv"), ["k", "y", "z"], [["a", 100, 1], ["b", 200, 2]])
    df_l = DataFrame.read_csv(lp)
    df_r = DataFrame.read_csv(rp)

    q = (
        df_l.join(df_r, on="k", how="inner")
        .filter((df_l["y"] > 5) & (df_r["y_right"] < 150))
        .select("id", "k", "y_right")
    )

    with make_engine({"use_processes": False}) as eng:
        opt = optimize(q._plan, eng._header)
        # Filter should be pushed below Project and into both Join children
        assert isinstance(opt, Project)
        assert isinstance(opt.children[0], Join)
        j = opt.children[0]
        assert isinstance(j.children[0], Filter)
        assert isinstance(j.children[1], Filter)
        # Verify un-renaming of y_right -> y on right side
        assert j.children[1].predicate.columns() == {"y"}

        text = q.explain(engine=eng)
        assert "Optimized Plan:" in text
        assert "predicate pushdown: on" in text


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
def test_predicate_pushdown_differential_across_joins(tmp_path, how):
    left = [
        {"id": 1, "k": "a", "x": 10},
        {"id": 2, "k": "b", "x": 50},
        {"id": 3, "k": None, "x": 20},
        {"id": 4, "k": "c", "x": 30},
    ]
    right = [
        {"k": "a", "x": 100, "w": 1},
        {"k": "d", "x": 200, "w": 2},
        {"k": None, "x": 300, "w": 3},
    ]
    lp = write_csv(
        str(tmp_path / "l.csv"), ["id", "k", "x"], [[r[c] for c in ("id", "k", "x")] for r in left]
    )
    rp = write_csv(
        str(tmp_path / "r.csv"), ["k", "x", "w"], [[r[c] for c in ("k", "x", "w")] for r in right]
    )

    dl = DataFrame.read_csv(lp)
    dr = DataFrame.read_csv(rp)
    q = dl.join(dr, on="k", how=how).filter((dl["x"] > 15) & (dr["w"] != 2))

    with make_engine({"use_processes": False, "predicate_pushdown": True}) as eng_on:
        got_on = q.collect(engine=eng_on)
    with make_engine({"use_processes": False, "predicate_pushdown": False}) as eng_off:
        got_off = q.collect(engine=eng_off)
    assert_same_rows(got_on, got_off)


def test_optimizer_topn_fusion(tmp_path):
    p = people_csv(str(tmp_path), make_people(100, seed=1))
    df = DataFrame.read_csv(p)
    q = df.sort("x", ascending=False).limit(5)
    opt = optimize(q._plan)
    assert isinstance(opt, TopN)
    assert opt.n == 5


# ---------------- Adaptive broadcast join ----------------
def test_broadcast_join_used_for_small_right(tmp_path):
    left = make_people(500, seed=2, n_keys=10)
    lp = people_csv(str(tmp_path), left)
    right = [{"k_str": f"key{i}", "city": f"C{i}"} for i in range(5)]
    rp = write_csv(
        str(tmp_path / "dim.csv"), ["k_str", "city"], [[r["k_str"], r["city"]] for r in right]
    )

    for how in ("inner", "left"):
        with make_engine(
            {"use_processes": False, "n_workers": 2, "broadcast_threshold_bytes": 1 << 20}
        ) as eng:
            got = (
                DataFrame.read_csv(lp)
                .join(DataFrame.read_csv(rp), on="k_str", how=how)
                .collect(engine=eng)
            )
            bstats = [s for s in eng.stats if s["kind"] == "broadcast-join"]
            assert len(bstats) == 1
            assert bstats[0]["strategy"] == "broadcast"
            assert not [s for s in eng.stats if s["kind"] == "reduce-join"]
            assert_same_rows(got, ref_join(left, right, ["k_str"], how))


def test_broadcast_join_swaps_when_left_is_small(tmp_path):
    small = [{"k_str": f"key{i}", "tag": f"T{i}"} for i in range(4)]
    sp = write_csv(
        str(tmp_path / "small.csv"), ["k_str", "tag"], [[r["k_str"], r["tag"]] for r in small]
    )
    big = make_people(400, seed=3, n_keys=8)
    bp = people_csv(str(tmp_path), big)

    # Set threshold between small (~60 bytes) and big (~10KB)
    with make_engine(
        {"use_processes": False, "n_workers": 2, "broadcast_threshold_bytes": 1000}
    ) as eng:
        got = (
            DataFrame.read_csv(sp)
            .join(DataFrame.read_csv(bp), on="k_str", how="inner")
            .collect(engine=eng)
        )
        bstats = [s for s in eng.stats if s["kind"] == "broadcast-join"]
        assert len(bstats) == 1
        assert_same_rows(got, ref_join(small, big, ["k_str"], "inner"))


# ---------------- Right & Full Outer joins ----------------
@pytest.mark.parametrize("how", ["right", "outer"])
@pytest.mark.parametrize("budget", [None, 3000])
def test_right_and_outer_join_correctness_and_spill(tmp_path, how, budget):
    left = make_people(180, seed=11, n_keys=12)
    right = [{"k_str": f"key{i}", "y": i * 10, "extra": f"E{i}"} for i in range(5, 18)] + [
        {"k_str": None, "y": 999, "extra": "nullkey"}
    ]
    lp = people_csv(str(tmp_path), left)
    rp = write_csv(
        str(tmp_path / "r.csv"),
        ["k_str", "y", "extra"],
        [[r["k_str"], r["y"], r["extra"]] for r in right],
    )

    with make_engine(
        {
            "use_processes": False,
            "n_workers": 2,
            "chunk_size": 40,
            "memory_budget_bytes": budget,
            "broadcast_threshold_bytes": 0,
        }
    ) as eng:
        got = (
            DataFrame.read_csv(lp)
            .join(DataFrame.read_csv(rp), on="k_str", how=how)
            .collect(engine=eng)
        )
    assert_same_rows(got, ref_join(left, right, ["k_str"], how))


# ---------------- Distinct ----------------
@pytest.mark.parametrize("budget", [None, 2000])
def test_distinct_full_and_subset(tmp_path, budget):
    rows = make_people(300, seed=5, n_keys=8)
    p = people_csv(str(tmp_path), rows)
    with make_engine(
        {"use_processes": False, "n_workers": 2, "chunk_size": 50, "memory_budget_bytes": budget}
    ) as eng:
        got = DataFrame.read_csv(p).select("k_str", "k_int").distinct().collect(engine=eng)
        got_sub = DataFrame.read_csv(p).distinct("k_str").collect(engine=eng)

    want = [
        dict(t)
        for t in {tuple(sorted({"k_str": r["k_str"], "k_int": r["k_int"]}.items())) for r in rows}
    ]
    assert_same_rows(got, want)
    assert len(got_sub) == len({r["k_str"] for r in rows})


# ---------------- Sort & TopN ----------------
@pytest.mark.parametrize("budget", [None, 1500])
def test_external_merge_sort_single_and_multi_partition(tmp_path, budget):
    rows = make_people(250, seed=7, n_keys=10)
    p = people_csv(str(tmp_path), rows)
    # Multi-partition via small scan_split_bytes
    with make_engine(
        {
            "use_processes": False,
            "n_workers": 3,
            "scan_split_bytes": 1500,
            "chunk_size": 40,
            "memory_budget_bytes": budget,
        }
    ) as eng:
        got = DataFrame.read_csv(p).sort("k_int", "x", ascending=[True, False]).collect(engine=eng)

    def ref_key(r):
        ki = (1, 0) if r["k_int"] is None else (0, r["k_int"])
        xv = (1, 0) if r["x"] is None else (0, -r["x"])
        return (ki, xv)

    want = sorted(rows, key=ref_key)
    assert len(got) == len(want)
    # Verify exact sort-key ordering (tie-breaking on equal keys may vary)
    assert [ref_key(r) for r in got] == [ref_key(r) for r in want]


def test_topn_bounded_heap_fusion(tmp_path):
    rows = make_people(400, seed=9, n_keys=15)
    p = people_csv(str(tmp_path), rows)
    with make_engine({"use_processes": False, "n_workers": 3, "scan_split_bytes": 2000}) as eng:
        got = DataFrame.read_csv(p).sort("y", ascending=False).limit(10).collect(engine=eng)
        assert any(s["kind"] == "topn" for s in eng.stats)
        assert not any(s["kind"] == "sort-merge" for s in eng.stats)

    want = sorted([r for r in rows if r["y"] is not None], key=lambda r: -r["y"])[:10]
    assert [r["y"] for r in got] == [r["y"] for r in want]


# ---------------- Intra-block skew splitting ----------------
def test_split_block_chunks_single_block():
    ch1 = Chunk({"k": [1, 2, 3]}, 3)
    ch2 = Chunk({"k": [4, 5, 6]}, 3)
    ch3 = Chunk({"k": [7, 8, 9]}, 3)
    blk = Block(items=[ch1, ch2, ch3], nbytes=300, count=9)
    pieces = split_block_chunks([blk], 3)
    assert len(pieces) == 3
    assert sum(b.count for p in pieces for b in p) == 9
