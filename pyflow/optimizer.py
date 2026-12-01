"""Logical query optimizer: predicate pushdown, Top-N fusion, project folding.

Rewrites a PlanNode tree into an equivalent, cheaper PlanNode tree without
mutating the input nodes.
"""

from __future__ import annotations

from .plan import (
    PlanNode,
    ScanCSV,
    Filter,
    Project,
    MapRows,
    WithColumn,
    Limit,
    GroupByAggregate,
    Join,
    Repartition,
    Sort,
    TopN,
    Distinct,
)
from .predicate import And, Predicate


def _split_conjuncts(pred: Predicate) -> list[Predicate]:
    if isinstance(pred, And):
        return _split_conjuncts(pred.a) + _split_conjuncts(pred.b)
    return [pred]


def _combine_conjuncts(preds: list[Predicate]) -> Predicate:
    cur = preds[0]
    for p in preds[1:]:
        cur = And(cur, p)
    return cur


def _schema_of(node: PlanNode, header_fn) -> list[str] | None:
    """Output column names of a plan node, or None if not statically known."""
    if isinstance(node, ScanCSV):
        return list(header_fn(node)) if header_fn is not None else None
    if isinstance(node, (Filter, Limit, Repartition, Sort, TopN)):
        return _schema_of(node.children[0], header_fn)
    if isinstance(node, Distinct):
        return _schema_of(node.children[0], header_fn)
    if isinstance(node, Project):
        return list(node.columns)
    if isinstance(node, WithColumn):
        cs = _schema_of(node.children[0], header_fn)
        if cs is None:
            return None
        return cs if node.column_name in cs else cs + [node.column_name]
    if isinstance(node, GroupByAggregate):
        return list(node.keys) + [o for o, _c, _f in node.specs]
    if isinstance(node, Join):
        ls = _schema_of(node.children[0], header_fn)
        rs = _schema_of(node.children[1], header_fn)
        if ls is None or rs is None:
            return None
        on = set(node.on)
        r_renamed = [c if c not in ls else f"{c}_right" for c in rs if c not in on]
        return list(ls) + r_renamed
    return None  # MapRows: unknown


def _clone_with(node: PlanNode, children: list[PlanNode]) -> PlanNode:
    if isinstance(node, ScanCSV):
        return node
    if isinstance(node, Filter):
        return Filter(children[0], node.predicate)
    if isinstance(node, Project):
        return Project(children[0], list(node.columns))
    if isinstance(node, MapRows):
        return MapRows(children[0], node.fn)
    if isinstance(node, WithColumn):
        return WithColumn(children[0], node.column_name, node.fn)
    if isinstance(node, Limit):
        return Limit(children[0], node.n)
    if isinstance(node, GroupByAggregate):
        return GroupByAggregate(children[0], list(node.keys), list(node.specs), node.num_partitions)
    if isinstance(node, Join):
        return Join(children[0], children[1], list(node.on), node.how, node.num_partitions)
    if isinstance(node, Repartition):
        return Repartition(children[0], node.num_partitions)
    if isinstance(node, Sort):
        return Sort(children[0], list(node.keys), list(node.ascending), node.num_partitions)
    if isinstance(node, TopN):
        return TopN(children[0], list(node.keys), list(node.ascending), node.n)
    if isinstance(node, Distinct):
        return Distinct(children[0], node.subset, node.num_partitions)
    raise TypeError(f"Unknown PlanNode: {type(node)}")


def _push_filter(pred: Predicate, child: PlanNode, header_fn) -> PlanNode:
    """Push a predicate as far down `child` as semantically valid."""
    conjuncts = _split_conjuncts(pred)
    return _push_conjuncts(conjuncts, child, header_fn)


def _push_conjuncts(conjuncts: list[Predicate], node: PlanNode, header_fn) -> PlanNode:
    if not conjuncts:
        return node

    # Merge adjacent Filter
    if isinstance(node, Filter):
        return _push_conjuncts(
            conjuncts + _split_conjuncts(node.predicate), node.children[0], header_fn
        )

    # Push past Project if all referenced columns are statically known
    if isinstance(node, Project):
        push, stay = [], []
        proj_set = set(node.columns)
        for p in conjuncts:
            pc = p.columns()
            if pc is not None and pc <= proj_set:
                push.append(p)
            else:
                stay.append(p)
        new_child = _push_conjuncts(push, node.children[0], header_fn) if push else node.children[0]
        res: PlanNode = Project(new_child, list(node.columns))
        return Filter(res, _combine_conjuncts(stay)) if stay else res

    # Push past Sort / Distinct / Repartition (all preserve row columns)
    if isinstance(node, (Sort, Distinct, Repartition)):
        # For Distinct(subset=...), only push predicates on subset columns? No:
        # Distinct returns one row per subset; filtering before Distinct only
        # preserves semantics if predicate depends solely on subset (or subset is None).
        if isinstance(node, Distinct) and node.subset is not None:
            sub = set(node.subset)
            push, stay = [], []
            for p in conjuncts:
                pc = p.columns()
                (push if (pc is not None and pc <= sub) else stay).append(p)
            new_child = _push_conjuncts(push, node.children[0], header_fn)
            res = _clone_with(node, [new_child])
            return Filter(res, _combine_conjuncts(stay)) if stay else res
        new_child = _push_conjuncts(conjuncts, node.children[0], header_fn)
        return _clone_with(node, [new_child])

    # Push grouping-key predicates below GroupByAggregate
    if isinstance(node, GroupByAggregate):
        key_set = set(node.keys)
        push, stay = [], []
        for p in conjuncts:
            pc = p.columns()
            if pc is not None and pc <= key_set:
                push.append(p)
            else:
                stay.append(p)
        new_child = _push_conjuncts(push, node.children[0], header_fn) if push else node.children[0]
        res = _clone_with(node, [new_child])
        return Filter(res, _combine_conjuncts(stay)) if stay else res

    # Push predicates below Join (respecting outer-join NULL semantics)
    if isinstance(node, Join):
        ls = _schema_of(node.children[0], header_fn)
        rs = _schema_of(node.children[1], header_fn)
        if ls is not None and rs is not None:
            lset = set(ls)
            on = set(node.on)
            rename = {c: (c if c not in lset else f"{c}_right") for c in rs if c not in on}
            inv_rename = {out_c: orig_c for orig_c, out_c in rename.items()}
            right_out = on | set(rename.values())

            lpush, rpush, stay = [], [], []
            for p in conjuncts:
                pc = p.columns()
                if pc is None:
                    stay.append(p)
                    continue
                pushed = False
                if node.how in ("inner", "left") and pc <= lset:
                    lpush.append(p)
                    pushed = True
                # For inner join on key-only predicate, we can also push to right!
                if node.how in ("inner", "right") and pc <= right_out:
                    if not pushed or (node.how == "inner" and pc <= on):
                        rp = p.rename_columns(inv_rename)
                        if rp is not None:
                            rpush.append(rp)
                            pushed = True
                if not pushed:
                    stay.append(p)

            left_child = (
                _push_conjuncts(lpush, node.children[0], header_fn) if lpush else node.children[0]
            )
            right_child = (
                _push_conjuncts(rpush, node.children[1], header_fn) if rpush else node.children[1]
            )
            res = Join(left_child, right_child, list(node.on), node.how, node.num_partitions)
            return Filter(res, _combine_conjuncts(stay)) if stay else res

    # Push past WithColumn if predicate doesn't read the newly created column
    if isinstance(node, WithColumn):
        push, stay = [], []
        for p in conjuncts:
            pc = p.columns()
            if pc is not None and node.column_name not in pc:
                push.append(p)
            else:
                stay.append(p)
        new_child = _push_conjuncts(push, node.children[0], header_fn) if push else node.children[0]
        res = _clone_with(node, [new_child])
        return Filter(res, _combine_conjuncts(stay)) if stay else res

    # Cannot push further (ScanCSV, MapRows, Limit, TopN, unresolved Join)
    return Filter(node, _combine_conjuncts(conjuncts))


def optimize(root: PlanNode, header_fn=None) -> PlanNode:
    """Apply logical optimizations bottom-up and top-down."""
    # 1. Bottom-up optimize children first
    opt_children = [optimize(c, header_fn) for c in root.children]
    node = _clone_with(root, opt_children)

    # 2. Top-N fusion: Limit(Sort(child, ...), n) -> TopN(child, ..., n)
    if isinstance(node, Limit) and isinstance(node.children[0], Sort):
        s = node.children[0]
        return TopN(s.children[0], list(s.keys), list(s.ascending), node.n)

    # 3. Redundant Project folding: Project(Project(child, c1), c2) -> Project(child, c2)
    if isinstance(node, Project) and isinstance(node.children[0], Project):
        inner = node.children[0]
        if set(node.columns) <= set(inner.columns):
            return Project(inner.children[0], list(node.columns))

    # 4. Predicate pushdown
    if isinstance(node, Filter):
        return _push_filter(node.predicate, node.children[0], header_fn)

    return node
