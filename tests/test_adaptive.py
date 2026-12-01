"""Adaptive shuffle: coalescing, skew splitting, and that results stay correct."""

import os
import random

import pytest

from pyflow import DataFrame, PyFlowConfig
from pyflow.executor import coalesce_target, is_skewed, plan_groups, split_blocks
from pyflow.tasks import Block
from helpers import assert_same_rows, make_engine, make_people, people_csv, ref_join, write_csv

MB = 1 << 20


def cfg(**kw):
    return PyFlowConfig(**kw)


# ---------------------- planner unit tests -----------------------------
def test_tiny_shuffle_collapses_to_one_partition():
    groups = plan_groups([1000] * 64, cfg(), n_workers=8)
    assert len(groups) == 1 and groups[0] == list(range(64))


def test_groups_are_contiguous_complete_and_bounded():
    rnd = random.Random(0)
    sizes = [rnd.randint(0, 40 * MB) for _ in range(64)]
    c = cfg(target_partition_bytes=64 * MB)
    groups = plan_groups(sizes, c, n_workers=4)
    assert [b for g in groups for b in g] == list(range(64))  # complete, in order
    tgt = coalesce_target(sum(sizes), c, 4)
    for g in groups:
        if len(g) > 1:  # multi-bucket => <= target
            assert sum(sizes[b] for b in g) <= tgt + 1


def test_parallelism_kept_for_medium_data():
    # 100 MB over 8 workers must not collapse into 2 x 64 MB tasks
    groups = plan_groups([100 * MB // 64] * 64, cfg(), n_workers=8)
    assert len(groups) >= 8


def test_static_mode_one_task_per_bucket():
    assert plan_groups([5] * 7, cfg(adaptive=False), 4) == [[b] for b in range(7)]


def test_all_empty_buckets():
    assert plan_groups([0] * 10, cfg(), 4) == [list(range(10))]


def test_is_skewed_rule():
    c = cfg(skew_factor=3, skew_min_bytes=100)
    sizes = [10, 12, 11, 9, 1000]
    assert is_skewed(1000, sizes, c) and not is_skewed(12, sizes, c)
    assert not is_skewed(1000, sizes, cfg(skew_factor=3, skew_min_bytes=5000))
    assert not is_skewed(5, [5], c)


def test_split_blocks_balances_and_keeps_everything():
    blocks = [Block(nbytes=n, items=[n]) for n in [90, 80, 10, 10, 10, 10, 10, 10, 10, 10]]
    pieces = split_blocks(blocks, 3)
    assert sum(len(p) for p in pieces) == len(blocks)
    loads = sorted(sum(b.nbytes for b in p) for p in pieces)
    assert loads[-1] - loads[0] <= 90
    assert len(split_blocks(blocks[:1], 5)) == 1


# ---------------------- integration ------------------------------------
def test_adaptive_uses_fewer_reduce_tasks_than_static(tmp_path):
    rows = make_people(400, seed=4)
    p = people_csv(str(tmp_path), rows)
    n = {}
    for name, kw in {
        "adaptive": dict(adaptive=True),
        "static": dict(adaptive=False, num_partitions=16),
    }.items():
        with make_engine(dict(use_processes=False, n_workers=4, chunk_size=100), **kw) as eng:
            got = DataFrame.read_csv(p).groupby("k_str").agg(s=("y", "sum")).collect(engine=eng)
            n[name] = [s for s in eng.stats if s["kind"] == "reduce-agg"][0]["tasks"]
            assert len(got) == len({r["k_str"] for r in rows})
    assert n["static"] == 16 and n["adaptive"] == 1


def _skewed_tables(tmp, n_left=4000, hot_frac=0.85, seed=0):
    rnd = random.Random(seed)
    left = [
        {
            "id": i,
            "k": "HOT" if rnd.random() < hot_frac else f"k{rnd.randint(0, 40)}",
            "v": rnd.randint(0, 99),
        }
        for i in range(n_left)
    ]
    right = [{"k": k, "w": i} for i, k in enumerate(["HOT", "HOT"] + [f"k{j}" for j in range(41)])]
    lp = write_csv(
        os.path.join(tmp, "L.csv"), ["id", "k", "v"], [[r["id"], r["k"], r["v"]] for r in left]
    )
    rp = write_csv(os.path.join(tmp, "R.csv"), ["k", "w"], [[r["k"], r["w"]] for r in right])
    return left, right, lp, rp


SKEW = dict(
    use_processes=False,
    n_workers=4,
    chunk_size=200,
    scan_split_bytes=4000,
    initial_buckets=16,
    min_partition_bytes=1,
    target_partition_bytes=30_000,
    skew_factor=3.0,
    skew_min_bytes=1,
    broadcast_threshold_bytes=0,
)


@pytest.mark.parametrize("how", ["inner", "left"])
def test_skew_join_splits_hot_bucket_and_stays_correct(tmp_path, how):
    left, right, lp, rp = _skewed_tables(str(tmp_path))
    with make_engine(SKEW) as eng:
        got = (
            DataFrame.read_csv(lp).join(DataFrame.read_csv(rp), on="k", how=how).collect(engine=eng)
        )
        st = [s for s in eng.stats if s["kind"] == "reduce-join"][0]
    assert st["skew_splits"] >= 1, st
    assert st["tasks"] > 1
    assert_same_rows(got, ref_join(left, right, ["k"], how))


def test_skew_split_reduces_critical_path(tmp_path):
    """The point of splitting: no single reduce task should hold the whole hot key."""
    left, right, lp, rp = _skewed_tables(str(tmp_path))
    res = {}
    for name, adaptive in (("adaptive", True), ("static", False)):
        with make_engine(
            SKEW, adaptive=adaptive, num_partitions=16, broadcast_threshold_bytes=0
        ) as eng:
            DataFrame.read_csv(lp).join(DataFrame.read_csv(rp), on="k").count(engine=eng)
            st = [s for s in eng.stats if s["kind"] == "reduce-join"][0]
            # On Windows thread_time() has 15.6ms tick resolution, so for fast (<100ms)
            # stages a single tick dominates; use perf_counter-based task_wall then.
            if st["task_cpu_sum"] >= 0.1:
                res[name] = (st["task_cpu_max"], st["task_cpu_sum"], st["tasks"])
            else:
                res[name] = (st["task_wall_max"], st["task_wall_sum"], st["tasks"])
    # max task time / total work = share of work on the critical path
    share_adaptive = res["adaptive"][0] / res["adaptive"][1]
    share_static = res["static"][0] / res["static"][1]
    assert share_adaptive < share_static, res


def test_right_skew_inner_join_splits_right_side(tmp_path):
    left, right, lp, rp = _skewed_tables(str(tmp_path))
    # swap roles: the big skewed table is on the right, small on the left
    with make_engine(SKEW) as eng:
        got = DataFrame.read_csv(rp).join(DataFrame.read_csv(lp), on="k").collect(engine=eng)
        st = [s for s in eng.stats if s["kind"] == "reduce-join"][0]
    assert st["skew_splits"] >= 1
    assert_same_rows(got, ref_join(right, left, ["k"], "inner"))


def test_no_skew_no_split(tmp_path):
    rows = make_people(600, seed=8, n_keys=40)
    p = people_csv(str(tmp_path), rows)
    r = write_csv(
        os.path.join(str(tmp_path), "r.csv"), ["k_str", "z"], [[f"key{i}", i] for i in range(40)]
    )
    with make_engine(SKEW) as eng:
        DataFrame.read_csv(p).join(DataFrame.read_csv(r), on="k_str").count(engine=eng)
        st = [s for s in eng.stats if s["kind"] == "reduce-join"][0]
    assert st["skew_splits"] == 0
