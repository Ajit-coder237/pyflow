"""Partial -> merge -> finalize aggregation states (the classical combiner contract).

State shapes:  sum/mean -> [total, n_non_null]   count -> [n]   min/max -> [value]
Aggregates ignore NULLs (None). sum/mean/min/max of an all-NULL group is None;
count of an all-NULL group is 0. ``count`` over the pseudo-column "*" counts rows.
"""

from __future__ import annotations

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
