"""Columnar batch: the unit of streaming, scheduling and memory accounting."""

from __future__ import annotations
from itertools import compress
from sys import getsizeof
from typing import Iterable


class Chunk:
    __slots__ = ("columns", "num_rows")

    def __init__(self, columns: dict[str, list], num_rows: int | None = None):
        self.columns = columns
        if columns:
            n = len(next(iter(columns.values())))
            for c, v in columns.items():
                if len(v) != n:
                    raise ValueError(f"Column {c!r} has {len(v)} values, expected {n}")
            self.num_rows = n
        else:  # zero-column chunks still carry a row count (needed for count())
            self.num_rows = int(num_rows or 0)

    def __repr__(self):
        return f"Chunk(rows={self.num_rows}, cols={list(self.columns)})"

    @classmethod
    def empty(cls, columns: Iterable[str]) -> "Chunk":
        return cls({c: [] for c in columns})

    def slice(self, start: int, end: int) -> "Chunk":
        if not self.columns:
            return Chunk({}, max(0, min(end, self.num_rows) - start))
        return Chunk({k: v[start:end] for k, v in self.columns.items()})

    def filter_mask(self, mask: list[bool]) -> "Chunk":
        if not self.columns:
            return Chunk({}, sum(1 for m in mask if m))
        return Chunk({k: list(compress(v, mask)) for k, v in self.columns.items()})

    def to_rows(self):
        cols = list(self.columns)
        arrays = [self.columns[c] for c in cols]
        for vals in zip(*arrays):
            yield dict(zip(cols, vals))

    @classmethod
    def from_rows(cls, rows: Iterable[dict], columns: list[str] | None = None) -> "Chunk":
        rows = list(rows)
        if columns is None:
            if not rows:
                return cls({})
            columns = list(rows[0].keys())
        return cls({c: [r.get(c) for r in rows] for c in columns})

    @classmethod
    def concat(cls, chunks: list["Chunk"], columns: list[str] | None = None) -> "Chunk":
        if columns is None:
            first = next((c for c in chunks if c.columns), None)
            columns = list(first.columns) if first else []
        if len(chunks) == 1:
            ch = chunks[0]
            if not ch.columns:
                return cls({c: [] for c in columns}, ch.num_rows)
            return cls({c: list(ch.columns[c]) for c in columns}, ch.num_rows)
        out = {c: [] for c in columns}
        total = 0
        for ch in chunks:
            total += ch.num_rows
            if ch.columns:
                for c in columns:
                    out[c].extend(ch.columns[c])
        return cls(out, total)

    def estimated_bytes(self) -> int:
        """Approximate in-memory size, sampled (cheap)."""
        n = self.num_rows
        if n == 0:
            return 0
        total = 0
        for vals in self.columns.values():
            step = max(1, n // 64)
            sample = vals[::step][:64]
            avg = sum(getsizeof(v) if v is not None else 0 for v in sample) / len(sample)
            total += int((avg + 8) * n)
        return total or n * 8
