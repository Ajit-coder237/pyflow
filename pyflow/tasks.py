"""Everything that runs on workers: pipelines, shuffle writers, reducers.

All functions here are module-level (picklable) and receive an ``env`` dict:

    dir            shared scratch directory (shuffle / spill files)
    files          True if workers may write files the driver can read back
    shuffle_files  True if shuffle blocks should go to files (data bypasses the driver)
    inline_max     task outputs larger than this are written to disk (if files)
    task_budget    per-task memory budget in bytes (None = unbounded)
    chunk_size     rows per output Chunk

Pipelines are *streaming*: scan -> filter -> project -> ... run one Chunk at a time,
so a task's memory is bounded by chunk_size, not by partition size.
"""

from __future__ import annotations
import gc
import heapq
import math
import os
import pickle
import time
import uuid
from dataclasses import dataclass

from .aggregations import AggTable, finalize, init_state, merge_into, partial_aggregate
from .chunk import Chunk
from .hashing import stable_hash, stable_hash1
from . import io as pio

_PROTO = pickle.HIGHEST_PROTOCOL
# Per-group cost of a partial-aggregation entry (key tuple + state lists + dict slot).
# Calibrated with tracemalloc on CPython 3.12 (str key, int/float states):
#   346 B (1 key, 1 agg), 554 B (1,3), 490 B (2,2), 634 B (3,3)  =>  ~200 + 45*keys + 105*aggs
_ENTRY_BASE, _ENTRY_PER_KEY, _ENTRY_PER_AGG = 200, 45, 105
# Per-group cost for columnar AggTable (1 dict slot + parallel list slots, no tuple/list wrappers).
_COL_ENTRY_BASE, _COL_ENTRY_PER_KEY, _COL_ENTRY_PER_AGG = 96, 24, 24


# ----------------------------- data containers -------------------------
def new_path(env: dict, tag: str) -> str:
    return os.path.join(env["dir"], f"{tag}-{uuid.uuid4().hex[:10]}.bin")


def iter_pickles(path: str):
    with open(path, "rb") as f:
        while True:
            try:
                yield pickle.load(f)
            except EOFError:
                return


@dataclass
class Partition:
    """A materialised piece of a dataset: in-memory chunks and/or spill files."""

    pid: int
    chunks: list | None = None
    paths: list | None = None
    nrows: int = 0
    nbytes: int = 0

    def iter_chunks(self):
        if self.chunks:
            yield from self.chunks
        for p in self.paths or []:
            yield from iter_pickles(p)

    def remove_files(self):
        for p in self.paths or []:
            _rm(p)


@dataclass
class Block:
    """One map task's output for one shuffle bucket (inline items or a file)."""

    path: str | None = None
    items: list | None = None
    nbytes: int = 0
    count: int = 0

    def iter_items(self):
        if self.items is not None:
            yield from self.items
        elif self.path is not None:
            yield from iter_pickles(self.path)

    def remove(self):
        if self.path:
            _rm(self.path)


def _rm(path: str):
    try:
        os.remove(path)
    except OSError:
        pass


# ----------------------------- sinks -----------------------------------
class CollectSink:
    """Accumulates output Chunks; moves them to disk if they get too large."""

    def __init__(self, env: dict, tag: str):
        self.env, self.tag = env, tag
        self.buf, self.nbytes, self.nrows = [], 0, 0
        self.f = self.path = None
        limit = None
        if env["files"]:
            if env["shuffle_files"]:  # process mode: keep big outputs off the driver
                limit = env["inline_max"]
            if env.get("task_budget"):
                b = env["task_budget"]
                limit = b if limit is None else min(limit, b)
        self.limit = limit

    def add(self, ch: Chunk):
        self.nrows += ch.num_rows
        self.nbytes += ch.estimated_bytes()
        if self.f is not None:
            pickle.dump(ch, self.f, _PROTO)
            return
        self.buf.append(ch)
        if self.limit is not None and self.nbytes > self.limit:
            self.path = new_path(self.env, self.tag)
            self.f = open(self.path, "wb")
            for c in self.buf:
                pickle.dump(c, self.f, _PROTO)
            self.buf = []

    def finish(self, pid: int) -> Partition:
        if self.f is not None:
            self.f.close()
            return Partition(pid, None, [self.path], self.nrows, self.nbytes)
        return Partition(pid, self.buf, None, self.nrows, self.nbytes)

    def abort(self):
        if self.f is not None:
            self.f.close()
            _rm(self.path)


class BucketSink:
    """Per-bucket output of a map task, spilled to disk when over budget."""

    def __init__(self, nb: int, env: dict, tag: str):
        self.nb, self.env, self.tag = nb, env, tag
        self.mem = [[] for _ in range(nb)]
        self.bsz, self.cnt = [0] * nb, [0] * nb
        self.files: dict[int, tuple] = {}
        self.total = 0
        self.budget = env.get("task_budget") if env["files"] else None
        self.to_files = env["shuffle_files"]

    def _fh(self, b: int):
        if b not in self.files:
            p = new_path(self.env, f"{self.tag}-b{b}")
            self.files[b] = (p, open(p, "ab"))
        return self.files[b][1]

    def _flush_bucket(self, b: int):
        if self.mem[b]:
            fh = self._fh(b)
            for o in self.mem[b]:
                pickle.dump(o, fh, _PROTO)
            self.mem[b] = []

    def add(self, b: int, obj, nbytes: int, count: int):
        self.mem[b].append(obj)
        self.bsz[b] += nbytes
        self.cnt[b] += count
        self.total += nbytes
        if self.budget is not None and self.total > self.budget:
            for i in range(self.nb):
                self._flush_bucket(i)
            self.total = 0

    def finish(self) -> list:
        out = []
        for b in range(self.nb):
            if b in self.files or (self.to_files and self.mem[b]):
                self._flush_bucket(b)
                path, fh = self.files[b]
                fh.close()
                out.append(Block(path=path, nbytes=self.bsz[b], count=self.cnt[b]))
            elif self.mem[b]:
                out.append(Block(items=self.mem[b], nbytes=self.bsz[b], count=self.cnt[b]))
            else:
                out.append(None)
        return out

    def abort(self):
        for p, fh in self.files.values():
            fh.close()
            _rm(p)


# ----------------------------- pipeline ops ----------------------------
def _op_gen(op: tuple, chunks):
    kind = op[0]
    if kind == "filter":
        pred = op[1]
        for ch in chunks:
            yield ch if ch.num_rows == 0 else ch.filter_mask(pred.mask(ch.columns))
    elif kind == "project":
        cols = op[1]
        for ch in chunks:
            if not ch.columns and ch.num_rows == 0:
                yield Chunk.empty(cols)
                continue
            missing = [c for c in cols if c not in ch.columns]
            if missing:
                raise KeyError(f"Unknown column(s) {missing}; have {list(ch.columns)}")
            yield Chunk({c: ch.columns[c] for c in cols}, ch.num_rows)
    elif kind == "map":
        fn = op[1]
        for ch in chunks:
            yield ch if ch.num_rows == 0 else Chunk.from_rows(fn(list(ch.to_rows())))
    elif kind == "with_column":
        name, fn = op[1], op[2]
        for ch in chunks:
            cols = dict(ch.columns)
            if ch.num_rows == 0:
                cols[name] = []
            else:
                vals = list(fn(list(ch.to_rows())))
                if len(vals) != ch.num_rows:
                    raise ValueError(
                        f"with_column fn returned {len(vals)} values for {ch.num_rows} rows"
                    )
                cols[name] = vals
            yield Chunk(cols, ch.num_rows)
    elif kind == "limit":
        remaining = op[1]
        if remaining <= 0:
            return
        for ch in chunks:
            take = min(remaining, ch.num_rows)
            yield ch if take == ch.num_rows else ch.slice(0, take)
            remaining -= take
            if remaining <= 0:
                return  # stops reading upstream early
    else:
        raise ValueError(f"unknown op {kind!r}")


def _apply_ops(chunks, ops):
    for op in ops:
        chunks = _op_gen(op, chunks)
    return chunks


def _source_chunks(src: tuple):
    kind = src[0]
    if kind == "range":
        _, path, start, end, header, types, delim, chunk_size, usecols = src
        return pio.iter_range_chunks(path, start, end, header, types, delim, chunk_size, usecols)
    if kind == "partition":
        return src[1].iter_chunks()
    raise ValueError(f"unknown source {kind!r}")


# ----------------------------- map-side shuffle writers ----------------
def _key_hashes(ch: Chunk, keys: list[str]) -> list[int]:
    missing = [k for k in keys if k not in ch.columns]
    if missing:
        raise KeyError(f"Unknown key column(s) {missing}; have {list(ch.columns)}")
    kc = [ch.columns[k] for k in keys]
    if len(kc) == 1:
        col = kc[0]
        hcache: dict = {}
        out: list[int] = []
        append = out.append
        for v in col:
            h = hcache.get(v)
            if h is None:
                h = stable_hash1(v)
                if len(hcache) < 4096:
                    hcache[v] = h
            append(h)
        return out
    return [stable_hash(t) for t in zip(*kc)]


def _shuffle_rows(
    chunks, keys, nb: int, sink: BucketSink, chunk_size: int, offset: int = 0
) -> list[str]:
    """Hash-partition rows into nb buckets (keys=None -> round-robin)."""
    columns: list[str] | None = None
    if nb == 1:
        for ch in chunks:
            if columns is None:
                columns = list(ch.columns)
            if ch.num_rows > 0:
                sink.add(0, ch, ch.estimated_bytes(), ch.num_rows)
        return columns or []

    acc: list[dict | None] = [None] * nb
    counts = [0] * nb
    rowno = offset

    def emit(b):
        ch = Chunk(acc[b], counts[b])
        sink.add(b, ch, ch.estimated_bytes(), ch.num_rows)
        acc[b], counts[b] = None, 0

    for ch in chunks:
        if columns is None:
            columns = list(ch.columns)
        n = ch.num_rows
        if n == 0:
            continue
        if keys is None:
            bidx = [(rowno + i) % nb for i in range(n)]
        else:
            bidx = [h % nb for h in _key_hashes(ch, keys)]
        rowno += n
        per: list[list[int]] = [[] for _ in range(nb)]
        for i, b in enumerate(bidx):
            per[b].append(i)
        ch_cols = ch.columns
        for b, idxs in enumerate(per):
            if not idxs:
                continue
            d = acc[b]
            if d is None:
                d = acc[b] = {c: [] for c in columns}
            if len(idxs) == 1:
                idx0 = idxs[0]
                for c in columns:
                    d[c].append(ch_cols[c][idx0])
            else:
                for c in columns:
                    col = ch_cols[c]
                    d[c].extend(map(col.__getitem__, idxs))
            counts[b] += len(idxs)
            if counts[b] >= chunk_size:
                emit(b)
    for b in range(nb):
        if acc[b] is not None:
            emit(b)
    return columns or []


def _agg_map(chunks, keys, specs, nb: int, sink: BucketSink, env: dict):
    chunk_iter = iter(chunks)
    first = next(chunk_iter, None)
    if first is None:
        return

    budget = env.get("task_budget") if env["files"] else None
    # Choose the combiner from a small sample: tuple-key aggregation is cheaper
    # for low-cardinality data, while a scalar sum dict is compact for nearly
    # unique single-key sums. The columnar table handles the remaining cases.
    use_legacy = False
    use_scalar_sum = False
    if keys and first.num_rows >= 1024:
        sample_n = min(2048, first.num_rows)
        if len(keys) == 1:
            sample = first.columns[keys[0]][:sample_n]
        else:
            sample = list(zip(*(first.columns[key][:sample_n] for key in keys)))
        unique_ratio = len(set(sample)) / len(sample) if sample else 0.0
        use_legacy = unique_ratio <= 0.5
        use_scalar_sum = (
            unique_ratio >= 0.9
            and len(keys) == 1
            and len(specs) == 1
            and specs[0][1] != "*"
            and specs[0][2] == "sum"
        )

    if use_scalar_sum:
        merged: dict = {}
        entry = _COL_ENTRY_BASE + _COL_ENTRY_PER_KEY + _COL_ENTRY_PER_AGG
        key_name = keys[0]
        value_name = specs[0][1]

        def fold_scalar_sum(chunk):
            key_col = chunk.columns[key_name]
            value_col = chunk.columns[value_name]
            for key, value in zip(key_col, value_col):
                if key not in merged:
                    merged[key] = None if value is None else 0 + value
                elif value is not None:
                    current = merged[key]
                    merged[key] = 0 + value if current is None else current + value

        def emit_scalar_sum():
            if not merged:
                return
            per_keys: list[list] = [[] for _ in range(nb)]
            per_values: list[list] = [[] for _ in range(nb)]
            for key, value in merged.items():
                bucket = stable_hash1(key) % nb
                per_keys[bucket].append(key)
                per_values[bucket].append(value)
            for bucket, key_col in enumerate(per_keys):
                if key_col:
                    n_bucket = len(key_col)
                    sink.add(
                        bucket,
                        ([key_col], [per_values[bucket]]),
                        n_bucket * entry,
                        n_bucket,
                    )
            merged.clear()

        fold_scalar_sum(first)
        for ch in chunk_iter:
            fold_scalar_sum(ch)
            if budget and len(merged) * entry > budget // 2:
                emit_scalar_sum()
        emit_scalar_sum()
        return

    if use_legacy:
        merged: dict = {}
        entry = _ENTRY_BASE + _ENTRY_PER_KEY * len(keys) + _ENTRY_PER_AGG * len(specs)

        def emit_legacy():
            if not merged:
                return
            per: dict[int, dict] = {}
            for kt, st in merged.items():
                per.setdefault(stable_hash(kt) % nb, {})[kt] = st
            for b, d in per.items():
                sink.add(b, d, len(d) * entry, len(d))
            merged.clear()

        partial_aggregate(first, keys, specs, into=merged)
        for ch in chunk_iter:
            partial_aggregate(ch, keys, specs, into=merged)
            if budget and len(merged) * entry > budget // 2:
                emit_legacy()
        emit_legacy()
        return

    table = AggTable(keys, specs)
    entry = _COL_ENTRY_BASE + _COL_ENTRY_PER_KEY * len(keys) + _COL_ENTRY_PER_AGG * len(specs)

    def emit():
        ng = table.n_groups
        if ng == 0:
            return
        kcols = table.key_cols
        scols = table.state_cols
        if nb == 1:
            sink.add(0, ([list(c) for c in kcols], [list(c) for c in scols]), ng * entry, ng)
            table.clear()
            return
        per: list[list[int]] = [[] for _ in range(nb)]
        if not keys:
            per[0].extend(range(ng))
        elif len(keys) == 1:
            for gid, key in enumerate(kcols[0]):
                per[stable_hash1(key) % nb].append(gid)
        else:
            for gid, key_tuple in enumerate(zip(*kcols)):
                per[stable_hash(key_tuple) % nb].append(gid)
        for b, gids in enumerate(per):
            if not gids:
                continue
            kcols_b = [[col[gid] for gid in gids] for col in kcols]
            scols_b = [[col[gid] for gid in gids] for col in scols]
            sink.add(b, (kcols_b, scols_b), len(gids) * entry, len(gids))
        table.clear()

    table.fold_chunk(first)
    for ch in chunk_iter:
        table.fold_chunk(ch)
        if budget and table.n_groups * entry > budget // 2:
            emit()  # map-side spill of the combiner table
    emit()


# ----------------------------- stage entry point -----------------------
def stage_task(src: tuple, ops: list, sink_spec: tuple, env: dict, tag: str, index: int = 0):
    """Run  source -> ops -> sink  for one partition."""
    chunks = _apply_ops(_source_chunks(src), ops)
    kind = sink_spec[0]
    if kind == "count":
        return sum(ch.num_rows for ch in chunks)
    if kind == "collect":
        sink = CollectSink(env, tag)
        try:
            for ch in chunks:
                sink.add(ch)
        except BaseException:
            sink.abort()
            raise
        return sink.finish(index)
    sink = None
    try:
        if kind == "agg":
            _, keys, specs, nb = sink_spec
            sink = BucketSink(nb, env, tag)
            _agg_map(chunks, keys, specs, nb, sink, env)
            return sink.finish(), None
        if kind == "bucket":
            _, keys, nb = sink_spec
            sink = BucketSink(nb, env, tag)
            cols = _shuffle_rows(chunks, keys, nb, sink, env["chunk_size"], offset=index)
            return sink.finish(), cols
        if kind == "distinct":
            _, subset, nb = sink_spec
            sink = BucketSink(nb, env, tag)
            cols = _distinct_map(chunks, subset, nb, sink, env)
            return sink.finish(), cols
    except BaseException:
        if sink is not None:
            sink.abort()
        raise
    raise ValueError(f"unknown sink {kind!r}")


# ----------------------------- reduce side -----------------------------
def sub_hash(h: int, k: int) -> int:
    """Secondary hash (independent of the bucket choice) for Grace splitting."""
    return (((h * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) >> 32) % k


def _emit_agg_table(table: AggTable, chunk_size: int, sink: CollectSink):
    cols = table.finalized_columns()
    n = table.n_groups if (table.n_groups > 0 or table.keys) else 1
    if n <= chunk_size:
        sink.add(Chunk(cols, n))
        return
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sink.add(Chunk({k: v[start:end] for k, v in cols.items()}, end - start))


def _emit_agg(acc: dict, keys, specs, chunk_size: int, sink: CollectSink):
    names = list(keys) + [o for o, _c, _f in specs]
    if not keys and not acc:  # global aggregate over zero rows
        acc = {(): [init_state(f) for _o, _c, f in specs]}
    cols = {n: [] for n in names}
    cnt, emitted = 0, False
    for kt, st in acc.items():
        for i, k in enumerate(keys):
            cols[k].append(kt[i])
        for j, (o, _c, f) in enumerate(specs):
            cols[o].append(finalize(st[j], f))
        cnt += 1
        if cnt >= chunk_size:
            sink.add(Chunk(cols))
            cols, cnt, emitted = {n: [] for n in names}, 0, True
    if cnt or not emitted:
        sink.add(Chunk(cols))


def _merge_pairs(pairs, fns, acc: dict):
    for kt, st in pairs:
        cur = acc.get(kt)
        if cur is None:
            acc[kt] = [list(s) for s in st]  # copy: never mutate map outputs
        else:
            for j, f in enumerate(fns):
                merge_into(cur[j], st[j], f)


def reduce_agg_task(blocks: list, keys, specs, env: dict, tag: str, pid: int = 0):
    total = sum(b.nbytes for b in blocks)
    budget = env.get("task_budget") if env["files"] else None
    sink = CollectSink(env, tag)
    item_iter = (item for blk in blocks for item in blk.iter_items())
    first_item = next(item_iter, None)

    def all_items():
        if first_item is not None:
            yield first_item
        yield from item_iter

    legacy_input = isinstance(first_item, dict)
    try:
        if budget and total > budget and keys:  # no keys => O(1) state, never spill
            k = max(2, math.ceil(total / budget))
            paths = [new_path(env, f"{tag}-g{i}") for i in range(k)]
            fhs = [open(path, "wb") for path in paths]
            bufs: list[list] = [[] for _ in range(k)]
            if legacy_input:
                entry = _ENTRY_BASE + _ENTRY_PER_KEY * len(keys) + _ENTRY_PER_AGG * len(specs)
            else:
                entry = (
                    _COL_ENTRY_BASE
                    + _COL_ENTRY_PER_KEY * len(keys)
                    + _COL_ENTRY_PER_AGG * len(specs)
                )
            max_buffered = max(64, budget // entry)
            buffered = 0

            def flush_all():
                nonlocal buffered
                for j in range(k):
                    if bufs[j]:
                        pickle.dump(bufs[j], fhs[j], _PROTO)
                        bufs[j] = []
                buffered = 0

            single_key = len(keys) == 1
            for item in all_items():
                if isinstance(item, tuple):
                    kcols_b, scols_b = item
                    n_b = len(kcols_b[0]) if kcols_b else 0
                    if n_b == 0:
                        continue
                    per_sub: list[list[int]] = [[] for _ in range(k)]
                    if single_key:
                        for idx, key in enumerate(kcols_b[0]):
                            per_sub[sub_hash(stable_hash1(key), k)].append(idx)
                    else:
                        for idx, key_tuple in enumerate(zip(*kcols_b)):
                            per_sub[sub_hash(stable_hash(key_tuple), k)].append(idx)
                    for j, idxs in enumerate(per_sub):
                        if idxs:
                            bufs[j].append(
                                (
                                    [[col[i] for i in idxs] for col in kcols_b],
                                    [[col[i] for i in idxs] for col in scols_b],
                                )
                            )
                            buffered += len(idxs)
                    if buffered >= max_buffered:
                        flush_all()
                else:
                    for key_tuple, state in item.items():
                        key_hash = (
                            stable_hash1(key_tuple[0]) if single_key else stable_hash(key_tuple)
                        )
                        bufs[sub_hash(key_hash, k)].append((key_tuple, state))
                        buffered += 1
                        if buffered >= max_buffered:
                            flush_all()
            flush_all()
            for fh in fhs:
                fh.close()

            fns = [fn for _o, _c, fn in specs]
            for path in paths:  # one sub-bucket in memory at a time
                acc = {} if legacy_input else AggTable(keys, specs)
                for batch in iter_pickles(path):
                    for entry in batch:
                        if isinstance(entry[0], list):
                            if isinstance(acc, dict):
                                table = AggTable(keys, specs)
                                table.merge_legacy_pairs(acc.items())
                                acc = table
                            acc.merge_batch(entry[0], entry[1])
                        elif isinstance(acc, dict):
                            _merge_pairs([entry], fns, acc)
                        else:
                            acc.merge_legacy_pairs([entry])
                if isinstance(acc, dict):
                    if acc:
                        _emit_agg(acc, keys, specs, env["chunk_size"], sink)
                elif acc.n_groups > 0:
                    _emit_agg_table(acc, env["chunk_size"], sink)
                _rm(path)
            if sink.nrows == 0:
                if legacy_input:
                    _emit_agg({}, keys, specs, env["chunk_size"], sink)
                else:
                    _emit_agg_table(AggTable(keys, specs), env["chunk_size"], sink)
        else:
            items = iter(all_items())
            first = next(items, None)
            if first is None:
                _emit_agg_table(AggTable(keys, specs), env["chunk_size"], sink)
            elif isinstance(first, dict):
                fns = [fn for _o, _c, fn in specs]
                acc = {}
                _merge_pairs(first.items(), fns, acc)
                table = None
                for item in items:
                    if isinstance(item, dict):
                        if table is None:
                            _merge_pairs(item.items(), fns, acc)
                        else:
                            table.merge_legacy_dict(item)
                    else:
                        if table is None:
                            table = AggTable(keys, specs)
                            table.merge_legacy_pairs(acc.items())
                            acc = None
                        table.merge_batch(item[0], item[1])
                if table is None:
                    _emit_agg(acc, keys, specs, env["chunk_size"], sink)
                else:
                    _emit_agg_table(table, env["chunk_size"], sink)
            else:
                acc = AggTable(keys, specs)
                acc.merge_batch(first[0], first[1])
                for item in items:
                    if isinstance(item, tuple):
                        acc.merge_batch(item[0], item[1])
                    else:
                        acc.merge_legacy_dict(item)
                _emit_agg_table(acc, env["chunk_size"], sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def join_schema(lcols: list[str], rcols: list[str], on: list[str]):
    rename = {c: (c if c not in lcols else f"{c}_right") for c in rcols if c not in on}
    return list(lcols) + list(rename.values()), rename


def _join_inmem(
    left_chunks,
    right_chunks,
    lcols,
    rcols,
    on,
    how,
    chunk_size,
    sink: CollectSink,
    swap: bool = False,
):
    """Execute hash join in memory.

    If ``swap=True`` (only valid for ``how == 'inner'``), ``left_chunks`` is the
    streamed probe side and ``right_chunks`` is the broadcast build side, while
    output column order still follows ``lcols`` (probe) vs ``rcols`` (build) —
    Wait: when ``swap=True`` we pass the original ``lcols`` and ``rcols`` so
    that output schema is always ``join_schema(lcols, rcols, on)``, while
    ``left_chunks`` holds ``rcols`` and ``right_chunks`` holds ``lcols``."""
    out_cols, rename = join_schema(lcols, rcols, on)
    if swap:
        # Build on original-left (passed as right_chunks), stream original-right (left_chunks)
        build = Chunk.concat(list(right_chunks), lcols)
    else:
        build = Chunk.concat(list(right_chunks), rcols)

    index: dict = {}
    bk = [build.columns[k] for k in on]
    single = len(on) == 1
    if single:
        for j, v in enumerate(bk[0]):
            if v is not None:
                prev = index.get(v)
                if prev is None:
                    index[v] = j
                elif type(prev) is int:
                    index[v] = [prev, j]
                else:
                    prev.append(j)
    else:
        for j, t in enumerate(zip(*bk)):
            if None not in t:
                prev = index.get(t)
                if prev is None:
                    index[t] = j
                elif type(prev) is int:
                    index[t] = [prev, j]
                else:
                    prev.append(j)

    rout = [(rename[c], build.columns[c]) for c in rcols if c not in on] if not swap else None
    emitted = False
    track_right = how in ("right", "outer") and not swap
    matched_r: set[int] = set()

    def emit(pch, pidx, bidx):
        out = {}
        if swap:
            # pidx indexes original-right (pch), bidx indexes original-left (build)
            for c in lcols:
                col = build.columns[c]
                out[c] = [col[j] for j in bidx]
            for c in rcols:
                if c not in on:
                    col = pch.columns[c]
                    out[rename[c]] = [col[i] for i in pidx]
        else:
            for c in lcols:
                col = pch.columns[c]
                out[c] = [col[i] for i in pidx]
            for name, col in rout:
                out[name] = (
                    [col[j] for j in bidx]
                    if how == "inner"
                    else [col[j] if j is not None else None for j in bidx]
                )
        sink.add(Chunk(out, len(pidx)))

    for pch in left_chunks:
        if pch.num_rows == 0:
            continue
        pk = [pch.columns[k] for k in on]
        keyiter = pk[0] if single else zip(*pk)
        pidx: list[int] = []
        bidx: list = []
        for i, k in enumerate(keyiter):
            m = None if (k is None if single else None in k) else index.get(k)
            if m is not None:
                if type(m) is int:
                    pidx.append(i)
                    bidx.append(m)
                    if track_right:
                        matched_r.add(m)
                else:
                    pidx.extend([i] * len(m))
                    bidx.extend(m)
                    if track_right:
                        matched_r.update(m)
            elif how in ("left", "outer") and not swap:
                pidx.append(i)
                bidx.append(None)
            if len(pidx) >= chunk_size:
                emit(pch, pidx, bidx)
                emitted = True
                pidx, bidx = [], []
        if pidx:
            emit(pch, pidx, bidx)
            emitted = True

    if track_right:
        unmatched = [j for j in range(build.num_rows) if j not in matched_r]
        for start in range(0, len(unmatched), chunk_size):
            batch = unmatched[start : start + chunk_size]
            out = {}
            for c in lcols:
                if c in on:
                    col = build.columns[c]
                    out[c] = [col[j] for j in batch]
                else:
                    out[c] = [None] * len(batch)
            for name, col in rout:
                out[name] = [col[j] for j in batch]
            sink.add(Chunk(out, len(batch)))
            emitted = True

    if not emitted:
        sink.add(Chunk.empty(out_cols))


def broadcast_join_task(
    src: tuple,
    ops: list,
    build_parts: list,
    lcols,
    rcols,
    on,
    how,
    swap: bool,
    env: dict,
    tag: str,
    pid: int = 0,
):
    """Streaming map-side broadcast hash join (zero shuffle on probe side)."""
    sink = CollectSink(env, tag)
    try:
        probe_chunks = _apply_ops(_source_chunks(src), ops)
        build_chunks = [ch for p in build_parts for ch in p.iter_chunks()]
        actual_build_cols = next((list(ch.columns) for ch in build_chunks if ch.columns), None)
        if actual_build_cols is not None:
            if swap:
                lcols = actual_build_cols
            else:
                rcols = actual_build_cols
        build_cols_chk = lcols if swap else rcols
        if build_cols_chk:
            miss = [k for k in on if k not in build_cols_chk]
            if miss:
                raise KeyError(f"Unknown key column(s) {miss}; have {build_cols_chk}")

        probe_it = iter(probe_chunks)
        first = next(probe_it, None)
        if first is None:
            if not swap and lcols is not None:
                _join_inmem(
                    [],
                    build_chunks,
                    lcols,
                    rcols or [],
                    on,
                    how,
                    env["chunk_size"],
                    sink,
                    swap=False,
                )
            elif swap and rcols is not None:
                _join_inmem(
                    [],
                    build_chunks,
                    lcols or [],
                    rcols,
                    on,
                    how,
                    env["chunk_size"],
                    sink,
                    swap=True,
                )
            else:
                sink.add(Chunk.empty(lcols or rcols or []))
        else:
            if not swap:
                lcols = list(first.columns) if first.columns else (lcols or [])
            else:
                rcols = list(first.columns) if first.columns else (rcols or [])
            probe_cols_chk = rcols if swap else lcols
            if probe_cols_chk:
                miss = [k for k in on if k not in probe_cols_chk]
                if miss:
                    raise KeyError(f"Unknown key column(s) {miss}; have {probe_cols_chk}")

            def _chained():
                yield first
                yield from probe_it

            _join_inmem(
                _chained(), build_chunks, lcols, rcols, on, how, env["chunk_size"], sink, swap=swap
            )
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def _grace_split_rows(blocks, on, k: int, env: dict, tag: str) -> list[str]:
    paths = [new_path(env, f"{tag}-g{i}") for i in range(k)]
    fhs = [open(p, "wb") for p in paths]
    try:
        for blk in blocks:
            for ch in blk.iter_items():
                if ch.num_rows == 0:
                    continue
                per: dict[int, list[int]] = {}
                for i, h in enumerate(_key_hashes(ch, on)):
                    per.setdefault(sub_hash(h, k), []).append(i)
                for s, idxs in per.items():
                    sub = Chunk({c: [v[i] for i in idxs] for c, v in ch.columns.items()})
                    pickle.dump(sub, fhs[s], _PROTO)
    finally:
        for fh in fhs:
            fh.close()
    return paths


def reduce_join_task(
    lblocks: list, rblocks: list, lcols, rcols, on, how, env: dict, tag: str, pid: int = 0
):
    budget = env.get("task_budget") if env["files"] else None
    rbytes = sum(b.nbytes for b in rblocks)
    cs = env["chunk_size"]
    sink = CollectSink(env, tag)
    try:
        if budget and rbytes > budget:  # Grace hash join
            k = max(2, math.ceil(rbytes / budget))
            lp = _grace_split_rows(lblocks, on, k, env, tag + "L")
            rp = _grace_split_rows(rblocks, on, k, env, tag + "R")
            for a, b in zip(lp, rp):
                _join_inmem(iter_pickles(a), list(iter_pickles(b)), lcols, rcols, on, how, cs, sink)
                _rm(a)
                _rm(b)
        else:
            left = (ch for blk in lblocks for ch in blk.iter_items())
            right = [ch for blk in rblocks for ch in blk.iter_items()]
            _join_inmem(left, right, lcols, rcols, on, how, cs, sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def reduce_concat_task(blocks: list, env: dict, tag: str, pid: int = 0):
    sink = CollectSink(env, tag)
    try:
        for blk in blocks:
            for ch in blk.iter_items():
                sink.add(ch)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


# ----------------------------- distinct --------------------------------
def _distinct_map(
    chunks, subset: list[str] | None, nb: int, sink: BucketSink, env: dict
) -> list[str]:
    """Map-side deduplication into nb hash buckets, bounded by task_budget."""
    columns: list[str] | None = None
    seen: dict[tuple, tuple] = {}  # key_tuple -> row_tuple
    budget = env.get("task_budget") if env["files"] else None
    entry = _ENTRY_BASE + _ENTRY_PER_KEY * 4

    def emit():
        if not seen:
            return
        per: dict[int, list[tuple]] = {}
        for kt, rt in seen.items():
            per.setdefault(stable_hash(kt) % nb, []).append(rt)
        for b, rows in per.items():
            cols_d = {c: [r[ci] for r in rows] for ci, c in enumerate(columns)}
            ch = Chunk(cols_d, len(rows))
            sink.add(b, ch, ch.estimated_bytes(), ch.num_rows)
        seen.clear()

    for ch in chunks:
        if columns is None:
            columns = list(ch.columns)
            if subset is not None:
                missing = [k for k in subset if k not in ch.columns]
                if missing:
                    raise KeyError(f"Unknown distinct column(s) {missing}; have {columns}")
        if ch.num_rows == 0:
            continue
        kcols = subset if subset is not None else columns
        col_lists = [ch.columns[c] for c in columns]
        key_lists = [ch.columns[c] for c in kcols]
        for row_t, key_t in zip(zip(*col_lists), zip(*key_lists)):
            if key_t not in seen:
                seen[key_t] = row_t
                if budget and len(seen) * entry > budget // 2:
                    emit()
    emit()
    return columns or []


def _emit_distinct_rows(rows_iter, cols: list[str], chunk_size: int, sink: CollectSink):
    buf = {c: [] for c in cols}
    cnt, emitted = 0, False
    for rt in rows_iter:
        for ci, c in enumerate(cols):
            buf[c].append(rt[ci])
        cnt += 1
        if cnt >= chunk_size:
            sink.add(Chunk(buf, cnt))
            buf, cnt, emitted = {c: [] for c in cols}, 0, True
    if cnt or not emitted:
        sink.add(Chunk(buf, cnt))


def reduce_distinct_task(
    blocks: list, cols: list[str], subset: list[str] | None, env: dict, tag: str, pid: int = 0
):
    budget = env.get("task_budget") if env["files"] else None
    total = sum(b.nbytes for b in blocks)
    cs = env["chunk_size"]
    sink = CollectSink(env, tag)
    kcols = subset if subset is not None else cols
    kidx = [cols.index(c) for c in kcols] if cols else []
    try:
        if not cols:
            sink.add(Chunk.empty([]))
        elif budget and total > budget:
            k = max(2, math.ceil(total / budget))
            paths = [new_path(env, f"{tag}-dg{i}") for i in range(k)]
            fhs = [open(p, "wb") for p in paths]
            bufs: list[list] = [[] for _ in range(k)]
            entry = _ENTRY_BASE + _ENTRY_PER_KEY * len(kcols)
            max_buf = max(64, budget // entry)
            buffered = 0

            def flush_all():
                nonlocal buffered
                for j in range(k):
                    if bufs[j]:
                        pickle.dump(bufs[j], fhs[j], _PROTO)
                        bufs[j] = []
                buffered = 0

            for blk in blocks:
                for ch in blk.iter_items():
                    if ch.num_rows == 0:
                        continue
                    col_lists = [ch.columns[c] for c in cols]
                    for rt in zip(*col_lists):
                        kt = tuple(rt[i] for i in kidx)
                        bufs[sub_hash(stable_hash(kt), k)].append((kt, rt))
                        buffered += 1
                        if buffered >= max_buf:
                            flush_all()
            flush_all()
            for fh in fhs:
                fh.close()
            emitted_any = False
            for p in paths:
                seen: dict[tuple, tuple] = {}
                for pairs in iter_pickles(p):
                    for kt, rt in pairs:
                        if kt not in seen:
                            seen[kt] = rt
                if seen:
                    _emit_distinct_rows(seen.values(), cols, cs, sink)
                    emitted_any = True
                _rm(p)
            if not emitted_any:
                sink.add(Chunk.empty(cols))
        else:
            seen = {}
            for blk in blocks:
                for ch in blk.iter_items():
                    if ch.num_rows == 0:
                        continue
                    col_lists = [ch.columns[c] for c in cols]
                    for rt in zip(*col_lists):
                        kt = tuple(rt[i] for i in kidx)
                        if kt not in seen:
                            seen[kt] = rt
            _emit_distinct_rows(seen.values(), cols, cs, sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


# ----------------------------- sort & top-n ----------------------------
class _Desc:
    """Wrapper that reverses comparison order for descending sort keys."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other: "_Desc") -> bool:
        return other.v < self.v

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.v == other.v


def _sort_key_tuple(
    row_vals: tuple, kidx: list[int], ascending: list[bool], nulls_first: bool = False
) -> tuple:
    """Build a comparable tuple with NULLs last (or first) and per-column direction."""
    null_tag = (-1, 0) if nulls_first else (1, 0)
    parts = []
    for idx, asc in zip(kidx, ascending):
        v = row_vals[idx]
        if v is None:
            parts.append(null_tag)
        elif asc:
            parts.append((0, v))
        else:
            parts.append((0, _Desc(v)))
    return tuple(parts)


def _rows_to_chunks(rows: list[tuple], cols: list[str], chunk_size: int, sink: CollectSink):
    if not rows:
        sink.add(Chunk.empty(cols))
        return
    for start in range(0, len(rows), chunk_size):
        batch = rows[start : start + chunk_size]
        d = {c: [r[ci] for r in batch] for ci, c in enumerate(cols)}
        sink.add(Chunk(d, len(batch)))


def topn_map_task(
    src: tuple,
    ops: list,
    keys: list[str],
    ascending: list[bool],
    n: int,
    env: dict,
    tag: str,
    pid: int = 0,
):
    """Bounded O(n)-memory heap Top-N over a single partition."""
    chunks = _apply_ops(_source_chunks(src), ops)
    rev_asc = [not a for a in ascending]
    heap: list[tuple] = []  # min-heap keyed by reversed sort key (worst at top)
    cols: list[str] | None = None
    kidx: list[int] = []
    seq = 0

    for ch in chunks:
        if cols is None:
            cols = list(ch.columns)
            missing = [k for k in keys if k not in ch.columns]
            if missing:
                raise KeyError(f"Unknown sort column(s) {missing}; have {cols}")
            kidx = [cols.index(k) for k in keys]
        if ch.num_rows == 0 or n <= 0:
            continue
        col_lists = [ch.columns[c] for c in cols]
        for rt in zip(*col_lists):
            rk = _sort_key_tuple(rt, kidx, rev_asc, nulls_first=True)
            if len(heap) < n:
                heapq.heappush(heap, (rk, seq, rt))
            elif rk > heap[0][0]:
                heapq.heapreplace(heap, (rk, seq, rt))
            seq += 1

    heap.sort(key=lambda item: (item[0], item[1]), reverse=True)
    rows = [item[2] for item in heap]
    return cols or [], rows


def _external_sort_rows(
    rows_iter,
    cols: list[str],
    keys: list[str],
    ascending: list[bool],
    env: dict,
    tag: str,
    sink: CollectSink,
):
    """Budgeted k-way external merge sort over an iterator of row tuples."""
    kidx = [cols.index(k) for k in keys]
    budget = env.get("task_budget") if env["files"] else None
    cs = env["chunk_size"]
    run: list[tuple] = []
    run_bytes = 0
    run_paths: list[str] = []
    row_est = max(64, 48 * len(cols))

    def flush_run():
        nonlocal run, run_bytes
        if not run:
            return
        run.sort(key=lambda item: item[0])
        p = new_path(env, f"{tag}-run{len(run_paths)}")
        with open(p, "wb") as fh:
            for start in range(0, len(run), cs):
                pickle.dump(run[start : start + cs], fh, _PROTO)
        run_paths.append(p)
        run, run_bytes = [], 0

    for rt in rows_iter:
        sk = _sort_key_tuple(rt, kidx, ascending)
        run.append((sk, rt))
        run_bytes += row_est
        if budget and run_bytes >= budget:
            flush_run()

    if not run_paths:
        run.sort(key=lambda item: item[0])
        _rows_to_chunks([item[1] for item in run], cols, cs, sink)
        return

    flush_run()
    try:

        def _iter_run(path: str):
            for batch in iter_pickles(path):
                yield from batch

        merged = heapq.merge(*[_iter_run(p) for p in run_paths], key=lambda item: item[0])
        buf = {c: [] for c in cols}
        cnt, emitted = 0, False
        for _sk, rt in merged:
            for ci, c in enumerate(cols):
                buf[c].append(rt[ci])
            cnt += 1
            if cnt >= cs:
                sink.add(Chunk(buf, cnt))
                buf, cnt, emitted = {c: [] for c in cols}, 0, True
        if cnt or not emitted:
            sink.add(Chunk(buf, cnt))
    finally:
        for p in run_paths:
            _rm(p)


def sort_local_task(
    src: tuple, ops: list, keys: list[str], ascending: list[bool], env: dict, tag: str, pid: int = 0
):
    """Sort a single partition using budgeted external merge sort."""
    sink = CollectSink(env, tag)
    try:
        chunks = _apply_ops(_source_chunks(src), ops)
        cols: list[str] | None = None

        def _row_iter():
            nonlocal cols
            for ch in chunks:
                if cols is None:
                    cols = list(ch.columns)
                    missing = [k for k in keys if k not in ch.columns]
                    if missing:
                        raise KeyError(f"Unknown sort column(s) {missing}; have {cols}")
                if ch.num_rows == 0:
                    continue
                yield from zip(*[ch.columns[c] for c in cols])

        rows_gen = _row_iter()
        first_row = next(rows_gen, None)
        if first_row is None:
            sink.add(Chunk.empty(cols or []))
        else:

            def _all_rows():
                yield first_row
                yield from rows_gen

            _external_sort_rows(_all_rows(), cols, keys, ascending, env, tag, sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def sample_keys_task(
    part: Partition, keys: list[str], ascending: list[bool], max_samples: int = 64
):
    """Reservoir/stride sample of sort keys from one partition for range splitting."""
    samples: list[tuple] = []
    cols: list[str] | None = None
    kidx: list[int] = []
    step = max(1, part.nrows // max_samples)
    idx = 0
    for ch in part.iter_chunks():
        if cols is None:
            cols = list(ch.columns)
            missing = [k for k in keys if k not in ch.columns]
            if missing:
                raise KeyError(f"Unknown sort column(s) {missing}; have {cols}")
            kidx = [cols.index(k) for k in keys]
        if ch.num_rows == 0:
            continue
        col_lists = [ch.columns[c] for c in cols]
        for rt in zip(*col_lists):
            if idx % step == 0:
                samples.append(_sort_key_tuple(rt, kidx, ascending))
                if len(samples) >= max_samples:
                    return cols, samples
            idx += 1
    return cols or [], samples


def range_partition_task(
    part: Partition,
    cols: list[str],
    keys: list[str],
    ascending: list[bool],
    splitters: list[tuple],
    env: dict,
    tag: str,
):
    """Partition one Partition into len(splitters)+1 ordered range buckets."""
    import bisect

    nb = len(splitters) + 1
    sink = BucketSink(nb, env, tag)
    kidx = [cols.index(k) for k in keys]
    cs = env["chunk_size"]
    acc: list[list[tuple]] = [[] for _ in range(nb)]
    try:
        for ch in part.iter_chunks():
            if ch.num_rows == 0:
                continue
            col_lists = [ch.columns[c] for c in cols]
            for rt in zip(*col_lists):
                sk = _sort_key_tuple(rt, kidx, ascending)
                b = bisect.bisect_right(splitters, sk)
                acc[b].append(rt)
                if len(acc[b]) >= cs:
                    d = {c: [r[ci] for r in acc[b]] for ci, c in enumerate(cols)}
                    c_out = Chunk(d, len(acc[b]))
                    sink.add(b, c_out, c_out.estimated_bytes(), c_out.num_rows)
                    acc[b] = []
        for b in range(nb):
            if acc[b]:
                d = {c: [r[ci] for r in acc[b]] for ci, c in enumerate(cols)}
                c_out = Chunk(d, len(acc[b]))
                sink.add(b, c_out, c_out.estimated_bytes(), c_out.num_rows)
                acc[b] = []
        return sink.finish()
    except BaseException:
        sink.abort()
        raise


def reduce_sort_task(
    blocks: list,
    cols: list[str],
    keys: list[str],
    ascending: list[bool],
    env: dict,
    tag: str,
    pid: int = 0,
):
    """Sort-merge one range bucket using budgeted external merge sort."""
    sink = CollectSink(env, tag)
    try:

        def _row_iter():
            for blk in blocks:
                for ch in blk.iter_items():
                    if ch.num_rows == 0:
                        continue
                    yield from zip(*[ch.columns[c] for c in cols])

        rows_gen = _row_iter()
        first_row = next(rows_gen, None)
        if first_row is None:
            sink.add(Chunk.empty(cols))
        else:

            def _all_rows():
                yield first_row
                yield from rows_gen

            _external_sort_rows(_all_rows(), cols, keys, ascending, env, tag, sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def timed(fn, *args):
    """Run fn(*args); return ((wall_s, cpu_s), value).

    cpu_s is *thread CPU time*: unlike wall time it is unaffected by other tasks
    time-slicing the same core, so max(cpu_s) per stage is the critical path a
    machine with enough cores would see.

    The cyclic GC is paused for the task: our data (lists, dicts, tuples of scalars)
    is acyclic and freed by refcounting, but millions of live containers make every
    gen-2 collection expensive (measured 2x on high-cardinality group-bys)."""
    was_enabled = gc.isenabled()
    gc.disable()
    w0, c0 = time.perf_counter(), time.thread_time()
    try:
        value = fn(*args)
    finally:
        if was_enabled:
            gc.enable()
    return (time.perf_counter() - w0, time.thread_time() - c0), value
