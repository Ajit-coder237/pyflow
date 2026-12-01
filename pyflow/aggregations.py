"""Partial -> merge -> finalize aggregation states (the classical combiner contract).

State shapes:  sum/mean -> [total, n_non_null]   count -> [n]   min/max -> [value]
Aggregates ignore NULLs (None). sum/mean/min/max of an all-NULL group is None;
count of an all-NULL group is 0. ``count`` over the pseudo-column "*" counts rows.
"""

from __future__ import annotations

from itertools import repeat

SUPPORTED = ("sum", "count", "mean", "min", "max")
_INF, _NINF = float("inf"), float("-inf")


def init_state(fn: str) -> list:
    if fn in ("sum", "mean"):
        return [0, 0]
    if fn == "count":
        return [0]
    if fn == "min":
        return [_INF]
    if fn == "max":
        return [_NINF]
    raise ValueError(f"Unsupported aggregation {fn!r}. Supported: {list(SUPPORTED)}")


def merge_into(dst: list, src: list, fn: str) -> None:
    if fn in ("sum", "mean"):
        dst[0] += src[0]
        dst[1] += src[1]
    elif fn == "count":
        dst[0] += src[0]
    elif fn == "min":
        if src[0] < dst[0]:
            dst[0] = src[0]
    elif fn == "max":
        if src[0] > dst[0]:
            dst[0] = src[0]


def finalize(state: list, fn: str):
    if fn == "count":
        return state[0]
    if fn == "sum":
        return state[0] if state[1] else None
    if fn == "mean":
        return state[0] / state[1] if state[1] else None
    if fn == "min":
        return None if state[0] == _INF else state[0]
    if fn == "max":
        return None if state[0] == _NINF else state[0]
    raise ValueError(fn)


def normalize_specs(spec=None, named=None) -> list[tuple[str, str, str]]:
    """Accept {col: 'mean'}, {col: ['sum','mean']} and out=(col, fn) forms."""
    out: list[tuple[str, str, str]] = []
    if spec:
        for col, fns in spec.items():
            if isinstance(fns, str):
                out.append((col, col, fns))
            else:
                for fn in fns:
                    out.append((f"{col}_{fn}", col, fn))
    for name, (col, fn) in (named or {}).items():
        out.append((name, col, fn))
    if not out:
        raise ValueError("agg() needs at least one aggregation")
    seen = set()
    for o, _c, fn in out:
        if fn not in SUPPORTED:
            raise ValueError(f"Unsupported aggregation {fn!r}. Supported: {list(SUPPORTED)}")
        if o in seen:
            raise ValueError(f"Duplicate output column {o!r}")
        seen.add(o)
    return out


def partial_aggregate(chunk, keys: list[str], specs, into: dict | None = None) -> dict:
    """Fold one chunk into {key_tuple: [state per spec]} (map-side combine)."""
    result = {} if into is None else into
    n = chunk.num_rows
    if n == 0:
        return result
    fns = [fn for _o, _c, fn in specs]
    vcols = [None if c == "*" else chunk.columns[c] for _o, c, _fn in specs]
    if keys:
        kcols = [chunk.columns[k] for k in keys]
        keyiter = ((v,) for v in kcols[0]) if len(kcols) == 1 else zip(*kcols)
    else:
        keyiter = (() for _ in range(n))
    rng = range(len(fns))
    for i, kt in enumerate(keyiter):
        st = result.get(kt)
        if st is None:
            st = [init_state(f) for f in fns]
            result[kt] = st
        for j in rng:
            s, f, col = st[j], fns[j], vcols[j]
            v = 1 if col is None else col[i]
            if v is None:
                continue
            if f == "count":
                s[0] += 1
            elif f == "sum" or f == "mean":
                s[0] += v
                s[1] += 1
            elif f == "min":
                if v < s[0]:
                    s[0] = v
            elif f == "max":
                if v > s[0]:
                    s[0] = v
    return result


# ----------------------------- columnar aggregation table ----------------
# State column layout per spec:
#   "count" -> 1 col:  [cnt]           (init 0)
#   "sum"   -> 1 col:  [total_or_None] (init None; avoids separate count col)
#   "mean"  -> 2 cols: [total, cnt]    (init 0, 0)
#   "min"   -> 1 col:  [val_or_None]   (init None)
#   "max"   -> 1 col:  [val_or_None]   (init None)


def _spec_layout(specs):
    """Return (fns, col_offsets, inits) for a list of (out, col, fn) specs."""
    fns = [fn for _o, _c, fn in specs]
    offsets: list[int] = []
    inits: list = []
    pos = 0
    for fn in fns:
        offsets.append(pos)
        if fn == "count":
            inits.append(0)
            pos += 1
        elif fn == "mean":
            inits.extend((0, 0))
            pos += 2
        else:  # sum, min, max
            inits.append(None)
            pos += 1
    return fns, offsets, inits


class AggTable:
    """Columnar hash-aggregation table avoiding per-group tuple/list allocations.

    Keys are stored directly in ``index`` (raw scalar for 1 key, tuple for >1
    keys, ``()`` for 0 keys) mapping to a dense integer ``gid``, while key
    values and partial aggregate states live in parallel flat Python lists.
    """

    __slots__ = (
        "keys",
        "specs",
        "fns",
        "offsets",
        "inits",
        "index",
        "key_cols",
        "state_cols",
        "n_groups",
        "_single_key",
    )

    def __init__(self, keys: list[str], specs):
        self.keys = list(keys)
        self.specs = list(specs)
        self.fns, self.offsets, self.inits = _spec_layout(self.specs)
        self.index: dict = {}
        self.key_cols: list[list] = [[] for _ in self.keys]
        self.state_cols: list[list] = [[] for _ in self.inits]
        self.n_groups = 0
        self._single_key = len(self.keys) == 1

    def clear(self) -> None:
        self.index.clear()
        for c in self.key_cols:
            c.clear()
        for c in self.state_cols:
            c.clear()
        self.n_groups = 0

    def _get_or_create_gids(self, kcols: list[list], n: int) -> list[int]:
        index = self.index
        n_groups = self.n_groups
        gids = [0] * n
        if not self.keys:
            if n_groups == 0 and n > 0:
                index[()] = 0
                for sc, iv in zip(self.state_cols, self.inits):
                    sc.append(iv)
                self.n_groups = 1
            return gids
        if self._single_key:
            k0 = kcols[0]
            kc0 = self.key_cols[0]
            scols = self.state_cols
            inits = self.inits
            if len(inits) == 1:
                sc0, iv0 = scols[0], inits[0]
                for i, k in enumerate(k0):
                    gid = index.get(k)
                    if gid is None:
                        gid = n_groups
                        n_groups += 1
                        index[k] = gid
                        kc0.append(k)
                        sc0.append(iv0)
                    gids[i] = gid
            else:
                for i, k in enumerate(k0):
                    gid = index.get(k)
                    if gid is None:
                        gid = n_groups
                        n_groups += 1
                        index[k] = gid
                        kc0.append(k)
                        for sc, iv in zip(scols, inits):
                            sc.append(iv)
                    gids[i] = gid
        else:
            key_cols = self.key_cols
            scols = self.state_cols
            inits = self.inits
            nkeys = len(key_cols)
            for i, kt in enumerate(zip(*kcols)):
                gid = index.get(kt)
                if gid is None:
                    gid = n_groups
                    n_groups += 1
                    index[kt] = gid
                    for j in range(nkeys):
                        key_cols[j].append(kt[j])
                    for sc, iv in zip(scols, inits):
                        sc.append(iv)
                gids[i] = gid
        self.n_groups = n_groups
        return gids

    def fold_chunk(self, chunk) -> None:
        n = chunk.num_rows
        if n == 0:
            return
        if self._single_key and len(self.specs) == 1:
            _o, cname, fn = self.specs[0]
            k0 = chunk.columns[self.keys[0]]
            vcol = None if cname == "*" else chunk.columns[cname]
            values = repeat(1, n) if vcol is None else vcol
            index = self.index
            kc0 = self.key_cols[0]
            scols = self.state_cols
            n_groups = self.n_groups
            if fn == "sum":
                sums = scols[0]
                for k, v in zip(k0, values):
                    gid = index.get(k)
                    if gid is None:
                        index[k] = n_groups
                        n_groups += 1
                        kc0.append(k)
                        sums.append(None if v is None else 0 + v)
                    elif v is not None:
                        cur = sums[gid]
                        sums[gid] = 0 + v if cur is None else cur + v
                self.n_groups = n_groups
                return
            if fn == "count":
                cnts = scols[0]
                if vcol is None:
                    for k in k0:
                        gid = index.get(k)
                        if gid is None:
                            index[k] = n_groups
                            n_groups += 1
                            kc0.append(k)
                            cnts.append(1)
                        else:
                            cnts[gid] += 1
                else:
                    for k, v in zip(k0, vcol):
                        gid = index.get(k)
                        if gid is None:
                            index[k] = n_groups
                            n_groups += 1
                            kc0.append(k)
                            cnts.append(0 if v is None else 1)
                        elif v is not None:
                            cnts[gid] += 1
                self.n_groups = n_groups
                return
            if fn == "mean":
                sums, cnts = scols[0], scols[1]
                for k, v in zip(k0, values):
                    gid = index.get(k)
                    if gid is None:
                        index[k] = n_groups
                        n_groups += 1
                        kc0.append(k)
                        if v is None:
                            sums.append(0)
                            cnts.append(0)
                        else:
                            sums.append(v)
                            cnts.append(1)
                    elif v is not None:
                        sums[gid] += v
                        cnts[gid] += 1
                self.n_groups = n_groups
                return
            if fn == "min":
                mins = scols[0]
                for k, v in zip(k0, values):
                    gid = index.get(k)
                    if gid is None:
                        index[k] = n_groups
                        n_groups += 1
                        kc0.append(k)
                        mins.append(v)
                    elif v is not None:
                        cur = mins[gid]
                        if cur is None or v < cur:
                            mins[gid] = v
                self.n_groups = n_groups
                return
            if fn == "max":
                maxs = scols[0]
                for k, v in zip(k0, values):
                    gid = index.get(k)
                    if gid is None:
                        index[k] = n_groups
                        n_groups += 1
                        kc0.append(k)
                        maxs.append(v)
                    elif v is not None:
                        cur = maxs[gid]
                        if cur is None or v > cur:
                            maxs[gid] = v
                self.n_groups = n_groups
                return

        kcols = [chunk.columns[k] for k in self.keys]
        gids = self._get_or_create_gids(kcols, n)
        scols = self.state_cols

        for (_o, cname, fn), off in zip(self.specs, self.offsets):
            vcol = None if cname == "*" else chunk.columns[cname]
            values = repeat(1, n) if vcol is None else vcol
            if fn == "count":
                cnts = scols[off]
                if vcol is None:
                    for gid in gids:
                        cnts[gid] += 1
                else:
                    for gid, v in zip(gids, vcol):
                        if v is not None:
                            cnts[gid] += 1
            elif fn == "sum":
                sums = scols[off]
                for gid, v in zip(gids, values):
                    if v is not None:
                        cur = sums[gid]
                        sums[gid] = 0 + v if cur is None else cur + v
            elif fn == "mean":
                sums = scols[off]
                cnts = scols[off + 1]
                for gid, v in zip(gids, values):
                    if v is not None:
                        sums[gid] += v
                        cnts[gid] += 1
            elif fn == "min":
                mins = scols[off]
                for gid, v in zip(gids, values):
                    if v is not None:
                        cur = mins[gid]
                        if cur is None or v < cur:
                            mins[gid] = v
            elif fn == "max":
                maxs = scols[off]
                for gid, v in zip(gids, values):
                    if v is not None:
                        cur = maxs[gid]
                        if cur is None or v > cur:
                            maxs[gid] = v

    def merge_batch(self, kcols: list[list], scols: list[list]) -> None:
        """Merge a partial batch with one row per unique group key."""
        n = len(scols[0]) if scols else (len(kcols[0]) if kcols else 0)
        if n == 0:
            return

        # Map-side batches already contain one row per group. When a batch is
        # disjoint from the accumulated keys, append its columns directly and
        # avoid allocating a gid vector plus per-aggregate merge loops.
        if self.keys:
            if self._single_key:
                batch_keys = kcols[0]
            else:
                batch_keys = list(zip(*kcols))
            if not self.index or all(k not in self.index for k in batch_keys):
                base = self.n_groups
                for i, key in enumerate(batch_keys):
                    self.index[key] = base + i
                if self._single_key:
                    self.key_cols[0].extend(batch_keys)
                else:
                    for dst, src in zip(self.key_cols, kcols):
                        dst.extend(src)
                for dst, src in zip(self.state_cols, scols):
                    dst.extend(src)
                self.n_groups += n
                return

        gids = self._get_or_create_gids(kcols, n)
        dst_cols = self.state_cols

        for fn, off in zip(self.fns, self.offsets):
            if fn == "count":
                dst = dst_cols[off]
                src = scols[off]
                for gid, sv in zip(gids, src):
                    dst[gid] += sv
            elif fn == "sum":
                dst = dst_cols[off]
                src = scols[off]
                for gid, sv in zip(gids, src):
                    if sv is not None:
                        cur = dst[gid]
                        dst[gid] = 0 + sv if cur is None else cur + sv
            elif fn == "mean":
                dsum, dcnt = dst_cols[off], dst_cols[off + 1]
                ssum, scnt = scols[off], scols[off + 1]
                for gid, sv, sc in zip(gids, ssum, scnt):
                    dsum[gid] += sv
                    dcnt[gid] += sc
            elif fn == "min":
                dst = dst_cols[off]
                src = scols[off]
                for gid, sv in zip(gids, src):
                    if sv is not None:
                        cur = dst[gid]
                        if cur is None or sv < cur:
                            dst[gid] = sv
            elif fn == "max":
                dst = dst_cols[off]
                src = scols[off]
                for gid, sv in zip(gids, src):
                    if sv is not None:
                        cur = dst[gid]
                        if cur is None or sv > cur:
                            dst[gid] = sv

    def merge_legacy_pairs(self, pairs) -> None:
        """Merge an iterable of (key_tuple, [state, ...]) pairs from partial_aggregate()."""
        kcols = [[] for _ in self.keys]
        scols = [[] for _ in self.inits]
        for kt, st in pairs:
            for i in range(len(kcols)):
                kcols[i].append(kt[i])
            for j, (fn, off) in enumerate(zip(self.fns, self.offsets)):
                s = st[j]
                if fn == "count":
                    scols[off].append(s[0])
                elif fn == "sum":
                    scols[off].append(s[0] if s[1] else None)
                elif fn == "mean":
                    scols[off].append(s[0])
                    scols[off + 1].append(s[1])
                elif fn == "min":
                    scols[off].append(None if s[0] == _INF else s[0])
                elif fn == "max":
                    scols[off].append(None if s[0] == _NINF else s[0])
        if scols and scols[0]:
            self.merge_batch(kcols, scols)

    def merge_legacy_dict(self, d: dict) -> None:
        """Merge a legacy {key_tuple: [state, ...]} dict from partial_aggregate()."""
        if d:
            self.merge_legacy_pairs(d.items())

    def finalized_columns(self) -> dict[str, list]:
        """Return {col_name: list} for all key and finalized aggregate columns."""
        out: dict[str, list] = {}
        for k, col in zip(self.keys, self.key_cols):
            out[k] = col
        if self.n_groups == 0 and not self.keys:
            for o, _c, fn in self.specs:
                out[o] = [0 if fn == "count" else None]
            return out
        scols = self.state_cols
        for (o, _c, fn), off in zip(self.specs, self.offsets):
            if fn == "mean":
                sums, cnts = scols[off], scols[off + 1]
                out[o] = [s / c if c else None for s, c in zip(sums, cnts)]
            else:
                out[o] = scols[off]
        return out
