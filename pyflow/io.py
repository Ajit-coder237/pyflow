"""CSV reading: byte-range splits (parallel scan), streaming chunks, type inference.

A file is cut into byte ranges that each begin at a line start, so every worker can
read its own range independently and the driver never touches the data.

Limitation: range splitting assumes no quoted field contains a newline. ``plan_scan``
checks a sample for that and falls back to a sequential scan if it sees one; pass
``multiline=True`` to force the fallback (or ``False`` to skip the check).
"""
from __future__ import annotations
import csv
import io as _io
import os

from .chunk import Chunk

SAMPLE_BYTES = 1 << 20


# ----------------------------- header / schema ------------------------
def read_header(path: str, delimiter: str = ",") -> tuple[list[str], int]:
    """Return (column names, byte offset where data begins)."""
    with open(path, "rb") as f:
        line = f.readline()
        data_start = f.tell()
    if not line:
        return [], 0
    text = line.decode("utf-8-sig")
    header = next(csv.reader([text], delimiter=delimiter), [])
    return header, data_start


def _coerce_one(v: str):
    if v == "":
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def infer_types(path: str, header: list[str], data_start: int,
                delimiter: str = ",", n_rows: int = 5000) -> dict[str, str]:
    """Infer one type per column ('int' | 'float' | 'str') from the first rows.

    A single file-wide type per column keeps chunks consistent with each other
    (per-chunk inference could give int in one chunk and str in the next)."""
    rank = {c: 0 for c in header}          # 0=int, 1=float, 2=str
    with open(path, "rb") as f:
        f.seek(data_start)
        lines = []
        for _ in range(n_rows):
            ln = f.readline()
            if not ln:
                break
            lines.append(ln.decode("utf-8", "replace"))
    for row in csv.reader(lines, delimiter=delimiter):
        for c, v in zip(header, row):
            if v == "" or rank[c] == 2:
                continue
            if rank[c] == 0:
                try:
                    int(v); continue
                except ValueError:
                    rank[c] = 1
            try:
                float(v)
            except ValueError:
                rank[c] = 2
    return {c: ("int", "float", "str")[r] for c, r in rank.items()}


def _convert(col: list[str], typ: str) -> list:
    """Convert a column of strings; fast batch path, per-value fallback."""
    try:
        if typ == "int":
            return [int(v) if v != "" else None for v in col]
        if typ == "float":
            return [float(v) if v != "" else None for v in col]
        return [v if v != "" else None for v in col]
    except ValueError:
        return [_coerce_one(v) for v in col]


# ----------------------------- splitting ------------------------------
def _has_multiline_quotes(path: str, data_start: int, delimiter: str) -> bool:
    with open(path, "rb") as f:
        f.seek(data_start)
        sample = f.read(SAMPLE_BYTES)
    if b'"' not in sample:
        return False
    cut = sample.rfind(b"\n")
    if cut <= 0:
        return True
    text = sample[:cut + 1].decode("utf-8", "replace")
    physical = text.count("\n")
    logical = sum(1 for _ in csv.reader(_io.StringIO(text, newline=""), delimiter=delimiter))
    return logical < physical


def plan_scan(path: str, split_bytes: int | None, n_workers: int,
              delimiter: str = ",", multiline: bool | None = None):
    """Return (header, types, ranges). ranges=None means 'use sequential scan'."""
    header, data_start = read_header(path, delimiter)
    types = infer_types(path, header, data_start, delimiter)
    size = os.path.getsize(path)
    if multiline is None:
        multiline = _has_multiline_quotes(path, data_start, delimiter)
    if multiline:
        return header, types, None
    if split_bytes is None:
        # aim for ~4 splits per worker, but never below 4 MB or above 64 MB each
        split_bytes = max(4 << 20, min(64 << 20, size // max(1, n_workers * 4)))
    split_bytes = max(1, int(split_bytes))
    data_len = max(0, size - data_start)
    n_splits = max(1, -(-data_len // split_bytes))
    bounds = [data_start]
    with open(path, "rb") as f:
        for i in range(1, n_splits):
            b = data_start + i * split_bytes
            f.seek(b - 1)
            f.readline()                 # advance to the first line start >= b
            bounds.append(min(f.tell(), size))
    bounds.append(size)
    ranges = [(s, e) for s, e in zip(bounds, bounds[1:])]
    ranges = [(s, e) for s, e in ranges if e > s] or [(data_start, data_start)]
    return header, types, ranges


# ----------------------------- reading --------------------------------
def _lines(f, start: int, end: int):
    f.seek(start)
    pos = start
    while pos < end:
        line = f.readline()
        if not line:
            return
        pos += len(line)
        yield line.decode("utf-8", "replace")


def _rows_to_chunk(names, idxs, types, rows) -> Chunk:
    cols = {}
    for name, i in zip(names, idxs):
        try:
            raw = [r[i] for r in rows]
        except IndexError:                      # ragged rows: pad with ''
            raw = [r[i] if i < len(r) else "" for r in rows]
        cols[name] = _convert(raw, types.get(name, "str"))
    return Chunk(cols, len(rows))


def _select(header, usecols):
    if usecols is None:
        idxs = list(range(len(header)))
    else:
        idxs = [i for i, c in enumerate(header) if c in usecols]
    return [header[i] for i in idxs], idxs


def _iter_rows_chunks(row_iter, header, types, chunk_size, usecols):
    names, idxs = _select(header, usecols)
    buf, emitted = [], False
    for row in row_iter:
        if not row:                              # blank line
            continue
        buf.append(row)
        if len(buf) >= chunk_size:
            yield _rows_to_chunk(names, idxs, types, buf)
            buf, emitted = [], True
    if buf or not emitted:                       # always yield >=1 chunk (schema)
        yield _rows_to_chunk(names, idxs, types, buf)


def iter_range_chunks(path, start, end, header, types, delimiter=",",
                      chunk_size=50_000, usecols=None):
    """Stream Chunks for one byte range; memory is bounded by chunk_size."""
    with open(path, "rb") as f:
        reader = csv.reader(_lines(f, start, end), delimiter=delimiter)
        yield from _iter_rows_chunks(reader, header, types, chunk_size, usecols)


def iter_csv_chunks(path, chunk_size=50_000, delimiter=",", usecols=None, types=None):
    """Sequential whole-file scan (used for files with multi-line quoted fields)."""
    header, data_start = read_header(path, delimiter)
    types = types or infer_types(path, header, data_start, delimiter)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=delimiter)
        next(reader, None)
        yield from _iter_rows_chunks(reader, header, types, chunk_size, usecols)
