"""Logical plan nodes. Wide nodes trigger a shuffle stage; Limit is a barrier."""

from __future__ import annotations
from typing import Callable


class PlanNode:
    name = "node"
    is_wide = False

    def __init__(self, *children: "PlanNode"):
        self.children = list(children)

    def label(self) -> str:
        return self.name

    def tree(self, indent: int = 0) -> str:
        pad = "  " * indent
        lines = [f"{pad}{self.label()}"]
        for c in self.children:
            lines.append(c.tree(indent + 1))
        return "\n".join(lines)

    def __repr__(self):
        return self.label()


class ScanCSV(PlanNode):
    name = "ScanCSV"

    def __init__(
        self,
        path: str,
        chunk_size: int | None = None,
        delimiter: str = ",",
        multiline: bool | None = None,
    ):
        super().__init__()
        self.path, self.chunk_size, self.delimiter = path, chunk_size, delimiter
        self.multiline = multiline

    def label(self):
        return f"ScanCSV({self.path})"


class Filter(PlanNode):
    name = "Filter"

    def __init__(self, child, predicate):
        super().__init__(child)
        self.predicate = predicate

    def label(self):
        return f"Filter({type(self.predicate).__name__})"


class Project(PlanNode):
    name = "Project"

    def __init__(self, child, columns: list[str]):
        super().__init__(child)
        self.columns = columns

    def label(self):
        return f"Project({', '.join(self.columns)})"


class MapRows(PlanNode):
    name = "MapRows"

    def __init__(self, child, fn: Callable):
        super().__init__(child)
        self.fn = fn


class WithColumn(PlanNode):
    name = "WithColumn"

    def __init__(self, child, column_name: str, fn: Callable):
        super().__init__(child)
        self.column_name, self.fn = column_name, fn

    def label(self):
        return f"WithColumn({self.column_name})"


class Limit(PlanNode):
    name = "Limit"

    def __init__(self, child, n: int):
        super().__init__(child)
        self.n = n

    def label(self):
        return f"Limit({self.n})"


class GroupByAggregate(PlanNode):
    """specs: list of (output_name, input_column or '*', function)."""

    name = "GroupByAggregate"
    is_wide = True

    def __init__(
        self, child, keys: list[str], specs: list[tuple[str, str, str]], num_partitions: int
    ):
        super().__init__(child)
        self.keys, self.specs, self.num_partitions = keys, specs, num_partitions

    def label(self):
        aggs = ", ".join(f"{o}={f}({c})" for o, c, f in self.specs)
        return f"GroupByAggregate(keys=[{', '.join(self.keys)}], {aggs})  [shuffle]"


class Join(PlanNode):
    name = "Join"
    is_wide = True

    def __init__(self, left, right, on, how: str, num_partitions: int):
        super().__init__(left, right)
        self.on = [on] if isinstance(on, str) else list(on)
        if how not in ("inner", "left", "right", "outer"):
            raise ValueError(
                f"Unsupported join type {how!r}; use 'inner', 'left', 'right', or 'outer'"
            )
        self.how, self.num_partitions = how, num_partitions

    def label(self):
        return f"Join({self.how}, on={self.on})  [shuffle/broadcast]"


class Repartition(PlanNode):
    name = "Repartition"
    is_wide = True

    def __init__(self, child, num_partitions: int):
        super().__init__(child)
        self.num_partitions = num_partitions

    def label(self):
        return f"Repartition({self.num_partitions})  [shuffle]"


class Sort(PlanNode):
    name = "Sort"
    is_wide = True

    def __init__(
        self,
        child,
        keys: list[str],
        ascending: list[bool] | bool = True,
        num_partitions: int | None = None,
    ):
        super().__init__(child)
        self.keys = [keys] if isinstance(keys, str) else list(keys)
        if isinstance(ascending, bool):
            self.ascending = [ascending] * len(self.keys)
        else:
            self.ascending = list(ascending)
        if len(self.ascending) != len(self.keys):
            raise ValueError("ascending must match length of sort keys")
        self.num_partitions = num_partitions

    def label(self):
        dirs = ", ".join(f"{k} {'ASC' if a else 'DESC'}" for k, a in zip(self.keys, self.ascending))
        return f"Sort({dirs})  [external-merge]"


class TopN(PlanNode):
    name = "TopN"
    is_wide = True

    def __init__(self, child, keys: list[str], ascending: list[bool], n: int):
        super().__init__(child)
        self.keys, self.ascending, self.n = keys, ascending, n

    def label(self):
        dirs = ", ".join(f"{k} {'ASC' if a else 'DESC'}" for k, a in zip(self.keys, self.ascending))
        return f"TopN({dirs}, limit={self.n})  [bounded-heap]"


class Distinct(PlanNode):
    name = "Distinct"
    is_wide = True

    def __init__(self, child, subset: list[str] | None = None, num_partitions: int | None = None):
        super().__init__(child)
        self.subset = list(subset) if subset is not None else None
        self.num_partitions = num_partitions

    def label(self):
        cols = "all" if self.subset is None else ", ".join(self.subset)
        return f"Distinct({cols})  [shuffle]"
