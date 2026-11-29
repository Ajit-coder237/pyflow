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
import math
import os
import pickle
import time
import uuid
from dataclasses import dataclass

from .aggregations import finalize, init_state, merge_into, partial_aggregate
from .chunk import Chunk
from .hashing import stable_hash, stable_hash1
from . import io as pio

_PROTO = pickle.HIGHEST_PROTOCOL
# Per-group cost of a partial-aggregation entry (key tuple + state lists + dict slot).
# Calibrated with tracemalloc on CPython 3.12 (str key, int/float states):
#   346 B (1 key, 1 agg), 554 B (1,3), 490 B (2,2), 634 B (3,3)  =>  ~200 + 45*keys + 105*aggs
_ENTRY_BASE, _ENTRY_PER_KEY, _ENTRY_PER_AGG = 200, 45, 105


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
            if env["shuffle_files"]:          # process mode: keep big outputs off the driver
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
                        f"with_column fn returned {len(vals)} values for {ch.num_rows} rows")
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
                return                      # stops reading upstream early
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
        return pio.iter_range_chunks(path, start, end, header, types, delim,
                                     chunk_size, usecols)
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
        return [stable_hash1(v) for v in kc[0]]
    return [stable_hash(t) for t in zip(*kc)]


def _shuffle_rows(chunks, keys, nb: int, sink: BucketSink, chunk_size: int,
                  offset: int = 0) -> list[str]:
    """Hash-partition rows into nb buckets (keys=None -> round-robin)."""
    columns: list[str] | None = None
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
        per: dict[int, list[int]] = {}
        for i, b in enumerate(bidx):
            per.setdefault(b, []).append(i)
        for b, idxs in per.items():
            d = acc[b]
            if d is None:
                d = acc[b] = {c: [] for c in columns}
            for c in columns:
                col = ch.columns[c]
                d[c].extend([col[i] for i in idxs])
            counts[b] += len(idxs)
            if counts[b] >= chunk_size:
                emit(b)
    for b in range(nb):
        if acc[b] is not None:
            emit(b)
    return columns or []


def _agg_map(chunks, keys, specs, nb: int, sink: BucketSink, env: dict):
    merged: dict = {}
    entry = _ENTRY_BASE + _ENTRY_PER_KEY * len(keys) + _ENTRY_PER_AGG * len(specs)
    budget = env.get("task_budget") if env["files"] else None

    def emit():
        if not merged:
            return
        per: dict[int, dict] = {}
        for kt, st in merged.items():
            per.setdefault(stable_hash(kt) % nb, {})[kt] = st
        for b, d in per.items():
            sink.add(b, d, len(d) * entry, len(d))
        merged.clear()

    for ch in chunks:
        partial_aggregate(ch, keys, specs, into=merged)
        if budget and len(merged) * entry > budget // 2:
            emit()                         # map-side spill of the combiner table
    emit()


# ----------------------------- stage entry point -----------------------
def stage_task(src: tuple, ops: list, sink_spec: tuple, env: dict, tag: str,
               index: int = 0):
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
    except BaseException:
        if sink is not None:
            sink.abort()
        raise
    raise ValueError(f"unknown sink {kind!r}")


# ----------------------------- reduce side -----------------------------
def sub_hash(h: int, k: int) -> int:
    """Secondary hash (independent of the bucket choice) for Grace splitting."""
    return (((h * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) >> 32) % k


def _emit_agg(acc: dict, keys, specs, chunk_size: int, sink: CollectSink):
    names = list(keys) + [o for o, _c, _f in specs]
    if not keys and not acc:                   # global aggregate over zero rows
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
            acc[kt] = [list(s) for s in st]    # copy: never mutate map outputs
        else:
            for j, f in enumerate(fns):
                merge_into(cur[j], st[j], f)


def reduce_agg_task(blocks: list, keys, specs, env: dict, tag: str, pid: int = 0):
    fns = [f for _o, _c, f in specs]
    total = sum(b.nbytes for b in blocks)
    budget = env.get("task_budget") if env["files"] else None
    sink = CollectSink(env, tag)
    try:
        if budget and total > budget and keys:     # no keys => O(1) state, never spill
            k = max(2, math.ceil(total / budget))
            paths = [new_path(env, f"{tag}-g{i}") for i in range(k)]
            fhs = [open(p, "wb") for p in paths]
            bufs: list[list] = [[] for _ in range(k)]
            entry = _ENTRY_BASE + _ENTRY_PER_KEY * len(keys) + _ENTRY_PER_AGG * len(specs)
            max_buffered = max(64, budget // entry)     # total across ALL sub-buffers
            buffered = 0

            def flush_all():
                nonlocal buffered
                for j in range(k):
                    if bufs[j]:
                        pickle.dump(bufs[j], fhs[j], _PROTO)
                        bufs[j] = []
                buffered = 0

            for blk in blocks:
                for d in blk.iter_items():
                    for kt, st in d.items():
                        bufs[sub_hash(stable_hash(kt), k)].append((kt, st))
                        buffered += 1
                        if buffered >= max_buffered:
                            flush_all()
            flush_all()
            for fh in fhs:
                fh.close()
            for p in paths:                    # one sub-bucket in memory at a time
                acc: dict = {}
                for pairs in iter_pickles(p):
                    _merge_pairs(pairs, fns, acc)
                if acc:
                    _emit_agg(acc, keys, specs, env["chunk_size"], sink)
                _rm(p)
            if sink.nrows == 0:                    # nothing at all: emit schema chunk once
                _emit_agg({}, keys, specs, env["chunk_size"], sink)
        else:
            acc = {}
            for blk in blocks:
                for d in blk.iter_items():
                    _merge_pairs(d.items(), fns, acc)
            _emit_agg(acc, keys, specs, env["chunk_size"], sink)
    except BaseException:
        sink.abort()
        raise
    return sink.finish(pid)


def join_schema(lcols: list[str], rcols: list[str], on: list[str]):
    rename = {c: (c if c not in lcols else f"{c}_right") for c in rcols if c not in on}
    return list(lcols) + list(rename.values()), rename


def _join_inmem(left_chunks, right_chunks, lcols, rcols, on, how, chunk_size,
                sink: CollectSink):
    out_cols, rename = join_schema(lcols, rcols, on)
    right = Chunk.concat(list(right_chunks), rcols)
    index: dict = {}
    rk = [right.columns[k] for k in on]
    single = len(on) == 1
    if single:
        for j, v in enumerate(rk[0]):
            if v is not None:
                index.setdefault(v, []).append(j)
    else:
        for j, t in enumerate(zip(*rk)):
            if None not in t:
                index.setdefault(t, []).append(j)
    rout = [(rename[c], right.columns[c]) for c in rcols if c not in on]
    emitted = False

    def emit(lch, lidx, ridx):
        out = {}
        for c in lcols:
            col = lch.columns[c]
            out[c] = [col[i] for i in lidx]
        for name, col in rout:
            out[name] = ([col[j] for j in ridx] if how == "inner"
                         else [col[j] if j is not None else None for j in ridx])
        sink.add(Chunk(out, len(lidx)))

    for lch in left_chunks:
        if lch.num_rows == 0:
            continue
        lk = [lch.columns[k] for k in on]
        keyiter = lk[0] if single else zip(*lk)
        lidx: list[int] = []
        ridx: list = []
        for i, k in enumerate(keyiter):
            m = None if (k is None if single else None in k) else index.get(k)
            if m:
                lidx.extend([i] * len(m))
                ridx.extend(m)
            elif how == "left":
                lidx.append(i)
                ridx.append(None)
            if len(lidx) >= chunk_size:
                emit(lch, lidx, ridx)
                emitted = True
                lidx, ridx = [], []
        if lidx:
            emit(lch, lidx, ridx)
            emitted = True
    if not emitted:
        sink.add(Chunk.empty(out_cols))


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


def reduce_join_task(lblocks: list, rblocks: list, lcols, rcols, on, how,
                     env: dict, tag: str, pid: int = 0):
    budget = env.get("task_budget") if env["files"] else None
    rbytes = sum(b.nbytes for b in rblocks)
    cs = env["chunk_size"]
    sink = CollectSink(env, tag)
    try:
        if budget and rbytes > budget:           # Grace hash join
            k = max(2, math.ceil(rbytes / budget))
            lp = _grace_split_rows(lblocks, on, k, env, tag + "L")
            rp = _grace_split_rows(rblocks, on, k, env, tag + "R")
            for a, b in zip(lp, rp):
                _join_inmem(iter_pickles(a), list(iter_pickles(b)),
                            lcols, rcols, on, how, cs, sink)
                _rm(a); _rm(b)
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
