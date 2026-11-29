"""Byte-range splitting must read every row exactly once, for any split size."""
import pytest

from pyflow import io as pio
from helpers import write_csv, make_people, people_csv


def read_all_ranges(path, split_bytes, delim=","):
    header, types, ranges = pio.plan_scan(path, split_bytes, 1, delim, multiline=False)
    rows = []
    for s, e in ranges:
        for ch in pio.iter_range_chunks(path, s, e, header, types, delim, chunk_size=7):
            rows.extend(ch.to_rows())
    return rows, ranges


@pytest.mark.parametrize("split", [1, 2, 7, 31, 100, 1000, 10**6])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("trailing", [True, False])
def test_exactly_once(tmp_path, split, newline, trailing):
    rows = make_people(120, seed=2)
    cols = ["id", "k_str", "k_int", "x", "y"]
    p = write_csv(str(tmp_path / "a.csv"), cols, [[r[c] for c in cols] for r in rows],
                  newline=newline, trailing_newline=trailing)
    got, ranges = read_all_ranges(p, split)
    assert [r["id"] for r in got] == [r["id"] for r in rows]       # order preserved too
    # ranges tile the data region with no gaps or overlap
    for (s1, e1), (s2, _e2) in zip(ranges, ranges[1:]):
        assert e1 == s2


def test_header_only_and_empty(tmp_path):
    p = write_csv(str(tmp_path / "h.csv"), ["a", "b"], [])
    got, ranges = read_all_ranges(p, 10)
    assert got == []
    header, types, ranges = pio.plan_scan(p, 10, 1, ",", False)
    chunks = list(pio.iter_range_chunks(p, *ranges[0], header, types))
    assert chunks and list(chunks[0].columns) == ["a", "b"]       # schema survives


def test_blank_lines_ragged_rows_and_bom(tmp_path):
    p = str(tmp_path / "r.csv")
    with open(p, "wb") as f:
        f.write(b"\xef\xbb\xbfa,b,c\n1,2,3\n\n4,5\n6,7,8\n")
    got, _ = read_all_ranges(p, 5)
    assert got == [{"a": 1, "b": 2, "c": 3}, {"a": 4, "b": 5, "c": None},
                   {"a": 6, "b": 7, "c": 8}]


def test_type_inference_is_file_wide(tmp_path):
    rows = [[i, f"s{i}", i / 2 if i % 2 else i] for i in range(50)]
    p = write_csv(str(tmp_path / "t.csv"), ["i", "s", "f"], rows)
    got, _ = read_all_ranges(p, 40)
    assert all(isinstance(r["i"], int) and isinstance(r["s"], str) for r in got)
    assert all(isinstance(r["f"], float) for r in got)     # float col stays float in every chunk


def test_mixed_values_fall_back_without_crashing(tmp_path):
    p = str(tmp_path / "m.csv")
    # the odd value sits beyond the 5000-row inference sample
    open(p, "w").write("a\n" + "\n".join(str(i) for i in range(6000)) + "\nNOPE\n")
    got, _ = read_all_ranges(p, 10**7)
    assert got[-1]["a"] == "NOPE" and got[0]["a"] == 0 and got[5999]["a"] == 5999


def test_multiline_quoted_fields_use_sequential_scan(tmp_path):
    p = str(tmp_path / "q.csv")
    open(p, "w", newline="").write('id,txt\n1,"line one\nline two"\n2,plain\n3,"a,b"\n')
    header, types, ranges = pio.plan_scan(p, 8, 1, ",", multiline=None)
    assert ranges is None                              # auto-detected
    from pyflow import DataFrame
    from helpers import make_engine
    with make_engine("threads-adaptive") as eng:
        out = DataFrame.read_csv(p).collect(engine=eng)
    assert out[0]["txt"] == "line one\nline two" and len(out) == 3 and out[2]["txt"] == "a,b"


def test_usecols_parses_only_requested(tmp_path):
    rows = make_people(30)
    p = people_csv(str(tmp_path), rows)
    header, types, ranges = pio.plan_scan(p, 10**6, 1, ",", False)
    ch = next(pio.iter_range_chunks(p, *ranges[0], header, types, usecols={"id", "y"}))
    assert list(ch.columns) == ["id", "y"]
    ch0 = next(pio.iter_range_chunks(p, *ranges[0], header, types, usecols=set()))
    assert ch0.num_rows == 30 and ch0.columns == {}     # rows counted, nothing parsed
