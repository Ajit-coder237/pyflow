"""Column-expression predicates. Picklable by design so they can cross process boundaries.

Every predicate can report which columns it reads (``columns()``), which lets the
planner prune CSV columns that nothing downstream needs. ``None`` means "unknown,
assume all columns".
"""

from __future__ import annotations
import pickle


def _num_rows(columns: dict[str, list]) -> int:
    return len(next(iter(columns.values()))) if columns else 0


def _col(columns: dict[str, list], name: str) -> list:
    try:
        return columns[name]
    except KeyError:
        raise KeyError(f"Unknown column {name!r}; available: {list(columns)}") from None


class Predicate:
    def mask(self, columns: dict[str, list]) -> list[bool]:
        raise NotImplementedError

    def columns(self) -> set[str] | None:
        return None

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate | None":
        """Return a copy with column names remapped, or None if not safely rewritable."""
        return None

    def __and__(self, other):
        return And(self, _coerce(other))

    def __or__(self, other):
        return Or(self, _coerce(other))

    def __invert__(self):
        return Not(self)


class Comparison(Predicate):
    def __init__(self, col: str, op: str, other):
        self.col, self.op, self.other = col, op, other

    def columns(self):
        return {self.col}

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate":
        return Comparison(mapping.get(self.col, self.col), self.op, self.other)

    def mask(self, columns):
        vals = _col(columns, self.col)
        o, op = self.other, self.op
        if op == "gt":
            return [v is not None and v > o for v in vals]
        if op == "ge":
            return [v is not None and v >= o for v in vals]
        if op == "lt":
            return [v is not None and v < o for v in vals]
        if op == "le":
            return [v is not None and v <= o for v in vals]
        if op == "eq":
            return [v == o for v in vals]
        if op == "ne":
            return [v is not None and v != o for v in vals]
        raise ValueError(op)


class IsIn(Predicate):
    def __init__(self, col: str, values):
        self.col, self.values = col, set(values)

    def columns(self):
        return {self.col}

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate":
        return IsIn(mapping.get(self.col, self.col), self.values)

    def mask(self, columns):
        s = self.values
        return [v in s for v in _col(columns, self.col)]


class IsNull(Predicate):
    def __init__(self, col: str, negate: bool = False):
        self.col, self.negate = col, negate

    def columns(self):
        return {self.col}

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate":
        return IsNull(mapping.get(self.col, self.col), self.negate)

    def mask(self, columns):
        vals = _col(columns, self.col)
        return [v is not None for v in vals] if self.negate else [v is None for v in vals]


class And(Predicate):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def columns(self):
        ca, cb = self.a.columns(), self.b.columns()
        return None if ca is None or cb is None else ca | cb

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate | None":
        ra, rb = self.a.rename_columns(mapping), self.b.rename_columns(mapping)
        return And(ra, rb) if (ra is not None and rb is not None) else None

    def mask(self, columns):
        return [x and y for x, y in zip(self.a.mask(columns), self.b.mask(columns))]


class Or(Predicate):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def columns(self):
        ca, cb = self.a.columns(), self.b.columns()
        return None if ca is None or cb is None else ca | cb

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate | None":
        ra, rb = self.a.rename_columns(mapping), self.b.rename_columns(mapping)
        return Or(ra, rb) if (ra is not None and rb is not None) else None

    def mask(self, columns):
        return [x or y for x, y in zip(self.a.mask(columns), self.b.mask(columns))]


class Not(Predicate):
    def __init__(self, a):
        self.a = a

    def columns(self):
        return self.a.columns()

    def rename_columns(self, mapping: dict[str, str]) -> "Predicate | None":
        ra = self.a.rename_columns(mapping)
        return Not(ra) if ra is not None else None

    def mask(self, columns):
        return [not x for x in self.a.mask(columns)]


class ExprPredicate(Predicate):
    """Row-wise expression, e.g. 'age > 25 and salary < 100000'.

    Evaluated with no builtins, so it can read columns and use operators but cannot
    import modules or call functions. (This is a convenience, not a security
    boundary: do not feed it untrusted strings.)"""

    def __init__(self, expr: str):
        self.expr = expr
        self.code = compile(expr, "<pyflow-expr>", "eval")

    def __getstate__(self):  # code objects are not picklable
        return {"expr": self.expr}

    def __setstate__(self, state):
        self.expr = state["expr"]
        self.code = compile(self.expr, "<pyflow-expr>", "eval")

    def columns(self):
        return set(self.code.co_names)  # superset of the columns it reads

    def mask(self, columns):
        n = _num_rows(columns)
        keys = list(columns)
        arrays = [columns[k] for k in keys]
        code, out = self.code, []
        for vals in zip(*arrays) if keys else [()] * n:
            env = dict(zip(keys, vals))
            try:
                out.append(bool(eval(code, {"__builtins__": {}}, env)))
            except TypeError:  # e.g. None > 3 : SQL-style "unknown" => False
                out.append(False)
        return out


class CallablePredicate(Predicate):
    def __init__(self, fn):
        self.fn = fn

    def mask(self, columns):
        return list(self.fn(columns))


class Column:
    """Column reference usable in filter expressions: df['age'] > 25."""

    def __init__(self, name: str):
        self.name = name

    def __gt__(self, o):
        return Comparison(self.name, "gt", o)

    def __ge__(self, o):
        return Comparison(self.name, "ge", o)

    def __lt__(self, o):
        return Comparison(self.name, "lt", o)

    def __le__(self, o):
        return Comparison(self.name, "le", o)

    def __eq__(self, o):
        return Comparison(self.name, "eq", o)  # type: ignore

    def __ne__(self, o):
        return Comparison(self.name, "ne", o)  # type: ignore

    __hash__ = object.__hash__

    def isin(self, values):
        return IsIn(self.name, values)

    def isnull(self):
        return IsNull(self.name)

    def notnull(self):
        return IsNull(self.name, negate=True)


def _coerce(obj) -> Predicate:
    if isinstance(obj, Predicate):
        return obj
    if isinstance(obj, str):
        return ExprPredicate(obj)
    if callable(obj):
        try:
            pickle.dumps(obj)
        except Exception as e:
            raise ValueError(
                "Callable predicate must be picklable (module-level function or class "
                "instance; not a lambda/closure) so it can run on worker processes. "
                f"Underlying error: {e}"
            ) from e
        return CallablePredicate(obj)
    raise TypeError(f"Cannot coerce {type(obj)} to a predicate")
