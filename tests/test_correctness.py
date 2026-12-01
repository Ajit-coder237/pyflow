"""Randomised equivalence against pure-Python reference implementations,
across scheduler / adaptive / static / spill configurations."""

import os
import pytest

from pyflow import DataFrame
from helpers import (
    CONFIGS,
    assert_same_rows,
    make_engine,
    make_people,
    people_csv,
    ref_groupby,
    ref_join,
    write_csv,
)

NAMES = list(CONFIGS)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("corr"))
    rows = make_people(700, seed=3)
    return d, rows, people_csv(d, rows)


@pytest.mark.parametrize("cfg", NAMES)
def test_scan_and_count(data, cfg):
    _, rows, p = data
    with make_engine(cfg) as eng:
        df = DataFrame.read_csv(p)
        assert df.count(engine=eng) == len(rows)
        assert_same_rows(df.collect(engine=eng), rows)


@pytest.mark.parametrize("cfg", NAMES)
def test_filter_variants(data, cfg):
    _, rows, p = data
    with make_engine(cfg) as eng:
        df = DataFrame.read_csv(p)
        got = df.filter((df["y"] > 10) & (df["x"] < 20)).collect(engine=eng)
        want = [
            r
            for r in rows
            if r["y"] is not None and r["y"] > 10 and r["x"] is not None and r["x"] < 20
        ]
        assert_same_rows(got, want)
        assert_same_rows(
            df.filter("k_int >= 8").collect(engine=eng), [r for r in rows if r["k_int"] >= 8]
        )
        assert df.filter(df["y"].isnull()).count(engine=eng) == sum(r["y"] is None for r in rows)
        assert df.filter(df["k_str"].isin(["key1", "key2"])).count(engine=eng) == sum(
            r["k_str"] in ("key1", "key2") for r in rows
        )


@pytest.mark.parametrize("cfg", NAMES)
@pytest.mark.parametrize("keys", [["k_str"], ["k_int"], ["k_str", "k_int"]])
def test_groupby_all_aggs(data, cfg, keys):
    _, rows, p = data
    specs = [
        ("x_sum", "x", "sum"),
        ("x_mean", "x", "mean"),
        ("y_min", "y", "min"),
        ("y_max", "y", "max"),
        ("y_cnt", "y", "count"),
        ("n", "*", "count"),
    ]
    with make_engine(cfg) as eng:
        df = DataFrame.read_csv(p)
        named = {o: (c, f) for o, c, f in specs}
        got = df.groupby(*keys).agg(**named).collect(engine=eng)
        assert_same_rows(got, ref_groupby(rows, keys, specs))


@pytest.mark.parametrize("cfg", NAMES)
def test_global_aggregate(data, cfg):
    _, rows, p = data
    with make_engine(cfg) as eng:
        got = DataFrame.read_csv(p).agg(s=("y", "sum"), n=("*", "count")).collect(engine=eng)
        assert_same_rows(got, ref_groupby(rows, [], [("s", "y", "sum"), ("n", "*", "count")]))


@pytest.mark.parametrize("cfg", NAMES)
@pytest.mark.parametrize("how", ["inner", "left"])
@pytest.mark.parametrize("on", [["k_str"], ["k_int"]])
def test_join_matches_reference(tmp_path, cfg, how, on):
    rows = make_people(500, seed=5)
    left = people_csv(str(tmp_path), rows)
    # right side: duplicate keys, missing keys, NULL keys, colliding column name 'y'
    import random

    rnd = random.Random(9)
    rrows = []
    for i in range(60):
        kv = rnd.randint(0, 20)
        rrows.append(
            {
                "k_str": None if i % 17 == 0 else f"key{kv}",
                "k_int": None if i % 19 == 0 else kv,
                "y": rnd.randint(0, 5),
                "tag": f"t{i}",
            }
        )
    cols = ["k_str", "k_int", "y", "tag"]
    rp = write_csv(
        os.path.join(str(tmp_path), "r.csv"), cols, [[r[c] for c in cols] for r in rrows]
    )
    # the right file must expose only the join key we test plus payload columns
    drop = [c for c in ("k_str", "k_int") if c not in on]
    rrows2 = [{k: v for k, v in r.items() if k not in drop} for r in rrows]
    rcols = [c for c in cols if c not in drop]
    rp = write_csv(rp, rcols, [[r[c] for c in rcols] for r in rrows2])
    with make_engine(cfg) as eng:
        got = (
            DataFrame.read_csv(left)
            .join(DataFrame.read_csv(rp), on=on, how=how)
            .collect(engine=eng)
        )
    # reference sees the same columns the engine produced (left file has all 5)
    assert_same_rows(got, ref_join(rows, rrows2, on, how))


def test_pipeline_chain_and_reaggregate(data):
    _, rows, p = data
    with make_engine("threads-adaptive") as eng:
        df = DataFrame.read_csv(p)
        # groupby -> filter -> groupby (wide op feeding wide op)
        step1 = df.groupby("k_str", "k_int").agg(s=("y", "sum"))
        step2 = (
            step1.filter(step1["s"] > 0).groupby("k_str").agg(total=("s", "sum"), n=("*", "count"))
        )
        got = step2.collect(engine=eng)
        r1 = ref_groupby(rows, ["k_str", "k_int"], [("s", "y", "sum")])
        r1 = [r for r in r1 if r["s"] is not None and r["s"] > 0]
        assert_same_rows(
            got, ref_groupby(r1, ["k_str"], [("total", "s", "sum"), ("n", "*", "count")])
        )


def test_select_map_with_column(data):
    _, rows, p = data
    with make_engine("threads-adaptive") as eng:
        df = DataFrame.read_csv(p).select("id", "k_int")
        assert set(df.collect(engine=eng)[0]) == {"id", "k_int"}
        out = (
            DataFrame.read_csv(p)
            .with_column("dbl", _double_id)
            .select("id", "dbl")
            .collect(engine=eng)
        )
        assert all(r["dbl"] == 2 * r["id"] for r in out) and len(out) == len(rows)
        out = DataFrame.read_csv(p).map(_keep_even).collect(engine=eng)
        assert len(out) == sum(r["id"] % 2 == 0 for r in rows)


def _double_id(rows):
    return [r["id"] * 2 for r in rows]


def _keep_even(rows):
    return [r for r in rows if r["id"] % 2 == 0]


def test_repartition_preserves_rows(data):
    _, rows, p = data
    with make_engine("threads-adaptive") as eng:
        df = DataFrame.read_csv(p).repartition(5)
        parts = eng.eval(df._plan)
        assert len(parts) == 5 and sum(x.nrows for x in parts) == len(rows)
        assert_same_rows(df.collect(engine=eng), rows)
