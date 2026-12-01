import os

import pytest

import pyflow
from pyflow import DataFrame, set_config
from pyflow.executor import compute_usecols
from helpers import assert_same_rows, make_engine, make_people, people_csv, ref_groupby, write_csv

SMALL = dict(use_processes=False, n_workers=2, chunk_size=25, scan_split_bytes=600)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("api"))
    rows = make_people(500, seed=41)
    return d, rows, people_csv(d, rows)


# ---------------------- limit ------------------------------------------
@pytest.mark.parametrize("n", [0, 1, 7, 25, 26, 499, 500, 5000])
def test_limit_is_global_and_ordered(data, n):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        got = DataFrame.read_csv(p).limit(n).collect(engine=eng)
    assert [r["id"] for r in got] == [r["id"] for r in rows[:n]]


def test_limit_stops_early(data):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        DataFrame.read_csv(p).limit(3).collect(engine=eng)
        st = [s for s in eng.stats if s["kind"] == "limit"][-1]
    assert st["tasks"] < st["partitions_total"], st  # did not scan the whole file


def test_limit_before_filter_semantics(data):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        df = DataFrame.read_csv(p)
        got = df.limit(40).filter(df["k_int"] >= 8).collect(engine=eng)
    assert [r["id"] for r in got] == [r["id"] for r in rows[:40] if r["k_int"] >= 8]


def test_limit_after_groupby_and_head(data):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        got = (
            DataFrame.read_csv(p)
            .groupby("k_int")
            .agg(n=("*", "count"))
            .limit(3)
            .collect(engine=eng)
        )
        assert len(got) == 3
        assert len(DataFrame.read_csv(p).head(4, engine=eng)) == 4


# ---------------------- column pruning ---------------------------------
def test_compute_usecols_rules(data):
    _, _, p = data
    df = DataFrame.read_csv(p)
    scan = df._plan

    def need(frame, all_cols=True):
        return compute_usecols(frame._plan, all_cols)[id(scan)]

    assert need(df) is None
    assert need(df, False) == set()  # count(): parse nothing
    assert need(df.filter(df["y"] > 1), False) == {"y"}
    assert need(df.groupby("k_str").agg(s=("x", "sum"))) == {"k_str", "x"}
    assert need(df.groupby("k_str").agg(n=("*", "count"))) == {"k_str"}
    assert need(df.select("id", "x")) == {"id", "x"}
    assert need(df.filter("x > 3 and y < 2").select("id")) == {"id", "x", "y"}  # filter inputs kept
    assert need(df.select("id").filter(df["id"] > 3)) == {"id"}  # select bounds the need
    assert need(df.filter("x > 3").groupby("k_str").agg(n=("*", "count"))) >= {"x", "k_str"}
    assert need(df.map(_ident)) is None  # opaque => all
    assert need(df.filter(_callable_pred)) is None


def _ident(rows):
    return rows


def _callable_pred(columns):
    return [True] * len(next(iter(columns.values())))


def test_pruning_does_not_change_answers(data):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        df = DataFrame.read_csv(p)
        assert df.filter(df["y"] > 0).count(engine=eng) == sum(
            r["y"] is not None and r["y"] > 0 for r in rows
        )
        assert df.filter("x > 3 and y < 2").count(engine=eng) == sum(
            r["x"] is not None and r["y"] is not None and r["x"] > 3 and r["y"] < 2 for r in rows
        )
        assert_same_rows(
            df.groupby("k_int").agg(n=("*", "count")).collect(engine=eng),
            ref_groupby(rows, ["k_int"], [("n", "*", "count")]),
        )


def test_explain_shows_pruning(data, capsys):
    _, _, p = data
    df = DataFrame.read_csv(p)
    with make_engine(SMALL) as eng:
        text = df.groupby("k_str").agg(s=("y", "sum")).explain(engine=eng)
    assert "GroupByAggregate" in text and "ScanCSV" in text
    assert "['k_str', 'y']" in text and "adaptive shuffle: on" in text


# ---------------------- API validation ----------------------------------
def test_agg_forms_and_errors(data):
    _, rows, p = data
    with make_engine(SMALL) as eng:
        df = DataFrame.read_csv(p)
        out = df.groupby("k_int").agg({"y": ["sum", "max"]}).collect(engine=eng)
        assert set(out[0]) == {"k_int", "y_sum", "y_max"}
        assert df.groupby("k_int").count().collect(engine=eng)[0].keys() == {"k_int", "count"}
    with pytest.raises(ValueError, match="collide"):
        df.groupby("k_int").agg({"k_int": "sum"})
    with pytest.raises(ValueError, match="Unsupported aggregation"):
        df.groupby("k_int").agg({"y": "median"})
    with pytest.raises(ValueError, match="at least one"):
        df.groupby("k_int").agg()
    with pytest.raises(ValueError):
        df.groupby()
    with pytest.raises(ValueError, match="Unsupported join"):
        df.join(df, on="id", how="cross")


def test_lambdas_are_rejected_early(data):
    _, _, p = data
    df = DataFrame.read_csv(p)
    with pytest.raises(ValueError, match="picklable"):
        df.map(lambda rows: rows)
    with pytest.raises(ValueError, match="picklable"):
        df.with_column("z", lambda rows: [1] * len(rows))
    with pytest.raises(ValueError, match="picklable"):
        df.filter(lambda cols: [True])


def test_missing_join_key_reports_columns(data, tmp_path):
    _, _, p = data
    r = write_csv(str(tmp_path / "r.csv"), ["a", "b"], [[1, 2]])
    with make_engine(SMALL) as eng:
        with pytest.raises(RuntimeError, match="Unknown key column"):
            DataFrame.read_csv(p).join(DataFrame.read_csv(r), on="id").collect(engine=eng)


def test_null_semantics(tmp_path):
    p = write_csv(
        str(tmp_path / "n.csv"),
        ["k", "v"],
        [["a", 1], ["a", None], [None, 5], [None, 6], ["b", None]],
    )
    with make_engine(SMALL) as eng:
        df = DataFrame.read_csv(p)
        got = {
            r["k"]: r
            for r in df.groupby("k")
            .agg(s=("v", "sum"), c=("v", "count"), n=("*", "count"), m=("v", "mean"))
            .collect(engine=eng)
        }
    assert got["a"] == {"k": "a", "s": 1, "c": 1, "n": 2, "m": 1.0}
    assert got["b"]["s"] is None and got["b"]["c"] == 0 and got["b"]["m"] is None
    assert got[None]["s"] == 11 and got[None]["n"] == 2  # NULL forms its own group


def test_empty_and_header_only_inputs(tmp_path):
    p = write_csv(str(tmp_path / "e.csv"), ["k", "v"], [])
    q = write_csv(str(tmp_path / "f.csv"), ["k", "w"], [["a", 1]])
    with make_engine(SMALL) as eng:
        df = DataFrame.read_csv(p)
        assert df.count(engine=eng) == 0 and df.collect(engine=eng) == []
        assert df.groupby("k").agg(s=("v", "sum")).collect(engine=eng) == []
        assert df.agg(n=("*", "count"), s=("v", "sum")).collect(engine=eng) == [{"n": 0, "s": None}]
        assert df.join(DataFrame.read_csv(q), on="k").collect(engine=eng) == []
        left = DataFrame.read_csv(q).join(df, on="k", how="left").collect(engine=eng)
        assert left == [{"k": "a", "w": 1, "v": None}]


# ---------------------- shared default engine ---------------------------
def test_default_engine_reuse_and_config_change(data):
    _, rows, p = data
    try:
        set_config(use_processes=False, n_workers=2, chunk_size=40, scan_split_bytes=700)
        df = DataFrame.read_csv(p)
        assert df.count() == len(rows)
        e1 = pyflow.dataframe._session
        assert df.count() == len(rows) and pyflow.dataframe._session is e1  # reused
        set_config(adaptive=False)
        assert df.count() == len(rows) and pyflow.dataframe._session is not e1  # rebuilt
    finally:
        pyflow.stop()
        set_config(
            use_processes=True,
            adaptive=True,
            chunk_size=50_000,
            scan_split_bytes=None,
            n_workers=max(1, (os.cpu_count() or 2) - 1),
        )


def test_original_v1_scenarios_still_work(tmp_path):
    rows = [
        "name,age,department,salary",
        "alice,30,eng,100",
        "bob,25,eng,90",
        "carol,35,sales,80",
        "dave,28,sales,70",
        "eve,45,eng,120",
        "frank,22,sales,60",
        "grace,40,eng,110",
    ]
    p = str(tmp_path / "employees.csv")
    open(p, "w").write("\n".join(rows) + "\n")
    with make_engine(dict(SMALL, chunk_size=3)) as eng:
        df = DataFrame.read_csv(p)
        assert df.count(engine=eng) == 7
        assert {r["name"] for r in df.filter(df["age"] > 30).collect(engine=eng)} == {
            "carol",
            "eve",
            "grace",
        }
        res = {
            r["department"]: r["salary"]
            for r in df.groupby("department").agg({"salary": "mean"}).collect(engine=eng)
        }
        assert res["eng"] == pytest.approx(105) and res["sales"] == pytest.approx(70)


# ---------------------- differential: pruning must never change answers ---------
def _queries():
    """(name, builder(left, right) -> DataFrame) over a join with a colliding column 'y'."""
    return [
        (
            "join_groupby_left_col",
            lambda l, r: (
                l.join(r, on="k_str").groupby("k_int").agg(s=("x", "sum"), n=("*", "count"))
            ),
        ),
        (
            "join_groupby_right_col",
            lambda l, r: l.join(r, on="k_str").groupby("k_int").agg(s=("w", "sum")),
        ),
        (
            "join_collided_right",
            lambda l, r: l.join(r, on="k_str").groupby("k_str").agg(s=("y_right", "sum")),
        ),
        (
            "join_collided_left",
            lambda l, r: l.join(r, on="k_str").groupby("k_str").agg(s=("y", "sum")),
        ),
        (
            "join_both_y",
            lambda l, r: (
                l.join(r, on="k_str").groupby("k_str").agg(a=("y", "sum"), b=("y_right", "sum"))
            ),
        ),
        ("join_select", lambda l, r: l.join(r, on="k_str").select("id", "w")),
        ("join_select_collided", lambda l, r: l.join(r, on="k_str").select("id", "y_right")),
        ("join_filter_right", lambda l, r: l.join(r, on="k_str").filter("w > 5").select("id")),
        ("join_left_select", lambda l, r: l.join(r, on="k_str", how="left").select("id", "w")),
        (
            "join_left_groupby",
            lambda l, r: (
                l.join(r, on="k_str", how="left")
                .groupby("k_int")
                .agg(s=("w", "sum"), n=("*", "count"))
            ),
        ),
        ("join_count_only", lambda l, r: l.join(r, on="k_str")),
        (
            "join_composite",
            lambda l, r: l.join(r, on=["k_str", "k_int"]).groupby("k_int").agg(n=("*", "count")),
        ),
        (
            "join_of_filtered",
            lambda l, r: (
                l.filter("x > 0")
                .join(r.filter("w >= 3"), on="k_str")
                .groupby("k_str")
                .agg(s=("w", "sum"))
            ),
        ),
        (
            "nested_join",
            lambda l, r: (
                l.join(r, on="k_str")
                .join(r.select("k_str", "w"), on="k_str")
                .groupby("k_str")
                .agg(n=("*", "count"))
            ),
        ),
    ]


@pytest.mark.parametrize("name,build", _queries(), ids=[q[0] for q in _queries()])
def test_pruning_differential(tmp_path, name, build):
    rows = make_people(300, seed=51, n_keys=9)
    lp = people_csv(str(tmp_path), rows)
    rrows = [[f"key{i % 9}", i % 9, i % 4, i, f"t{i}"] for i in range(40)]
    rp = write_csv(str(tmp_path / "r.csv"), ["k_str", "k_int", "y", "w", "tag"], rrows)
    results = {}
    for pruning in (True, False):
        with make_engine(SMALL, column_pruning=pruning) as eng:
            l, r = DataFrame.read_csv(lp), DataFrame.read_csv(rp)
            q = build(l, r)
            results[pruning] = (q.collect(engine=eng), q.count(engine=eng))
    assert results[True][1] == results[False][1] == len(results[False][0])
    assert_same_rows(results[True][0], results[False][0])


def test_join_pruning_actually_prunes(tmp_path):
    rows = make_people(50, seed=1)
    lp = people_csv(str(tmp_path), rows)
    rp = write_csv(str(tmp_path / "r.csv"), ["k_str", "w", "junk1", "junk2"], [["key1", 1, 2, 3]])
    l, r = DataFrame.read_csv(lp), DataFrame.read_csv(rp)
    q = l.join(r, on="k_str").groupby("k_int").agg(s=("w", "sum"))
    from pyflow.executor import compute_usecols
    from pyflow import io as pio

    need = compute_usecols(q._plan, True, lambda sc: pio.read_header(sc.path)[0])
    assert need[id(l._plan)] == {"k_str", "k_int"}
    assert need[id(r._plan)] == {"k_str", "w"}
