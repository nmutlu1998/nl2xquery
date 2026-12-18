"""Target-independent intent plan (IR).

The plan captures *what* is asked (entities, filters, grouping/aggregation,
ordering, top-k, projection) using logical field paths.  It never records *how*
the data is reached (joins, embedded documents, ``$unwind``, ES ``nested``, graph
hops) -- that is the customizer's job.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Union

AGG_FUNCS = ("COUNT", "SUM", "AVG", "MIN", "MAX")
# canonical op name -> printed form
OPS = {
    "eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
    "in": "IN", "nin": "NOT IN", "contains": "CONTAINS", "startswith": "STARTS WITH",
    "endswith": "ENDS WITH", "regex": "MATCHES", "null": "IS NULL", "notnull": "IS NOT NULL",
}
NEGATE = {"eq": "ne", "ne": "eq", "gt": "lte", "lte": "gt", "lt": "gte", "gte": "lt",
          "in": "nin", "nin": "in", "null": "notnull", "notnull": "null"}
UNARY_OPS = {"null", "notnull"}
RANGE_OPS = {"gt", "gte", "lt", "lte"}
TEXT_OPS = {"contains", "startswith", "endswith", "regex"}


@dataclass(frozen=True)
class FieldRef:
    entity: str | None
    path: str

    def __str__(self) -> str:
        return f"{self.entity}.{self.path}" if self.entity else self.path


@dataclass(frozen=True)
class Agg:
    func: str                      # COUNT SUM AVG MIN MAX
    field: FieldRef | None = None  # None == COUNT(*)
    distinct: bool = False


Expr = Union[FieldRef, Agg]


@dataclass
class Pred:
    left: Expr
    op: str
    value: Any = None


@dataclass
class BoolOp:
    op: str                        # AND | OR | NOT
    args: list["Cond"]


Cond = Union[Pred, BoolOp]


@dataclass
class OrderItem:
    expr: Expr
    desc: bool = False


@dataclass
class Plan:
    entities: list[str]
    select: list[Expr] = field(default_factory=list)   # empty == all fields
    distinct: bool = False
    where: Cond | None = None
    group_by: list[FieldRef] = field(default_factory=list)
    having: Cond | None = None
    order_by: list[OrderItem] = field(default_factory=list)
    limit: int | None = None
    offset: int | None = None

    # ------------------------------------------------------------- queries
    @property
    def source(self) -> str:
        return self.entities[0] if self.entities else ""

    def aggregates(self) -> list[Agg]:
        out: list[Agg] = [e for e in self.select if isinstance(e, Agg)]
        for p in iter_preds(self.having):
            if isinstance(p.left, Agg):
                out.append(p.left)
        out += [o.expr for o in self.order_by if isinstance(o.expr, Agg)]
        seen, uniq = set(), []
        for a in out:
            if a not in seen:
                seen.add(a)
                uniq.append(a)
        return uniq

    def field_refs(self) -> Iterator[FieldRef]:
        for e in self.select:
            yield from _refs(e)
        for p in iter_preds(self.where):
            yield from _refs(p.left)
        yield from self.group_by
        for p in iter_preds(self.having):
            yield from _refs(p.left)
        for o in self.order_by:
            yield from _refs(o.expr)

    @property
    def intent(self) -> str:
        aggs = self.aggregates()
        if self.group_by:
            return "group_topk" if self.limit is not None and self.order_by else "group"
        if aggs and all(isinstance(e, Agg) for e in self.select):
            if len(self.select) == 1 and self.select[0] == Agg("COUNT"):
                return "count"
            return "aggregate"
        if self.limit is not None and self.order_by:
            return "topk"
        return "list"

    def to_text(self) -> str:
        from nl2xq.ir.grammar import print_plan
        return print_plan(self)

    def copy(self, **kw) -> "Plan":
        return replace(self, **kw)


def _refs(e: Expr) -> Iterator[FieldRef]:
    if isinstance(e, FieldRef):
        yield e
    elif isinstance(e, Agg) and e.field is not None:
        yield e.field


def iter_preds(c: Cond | None) -> Iterator[Pred]:
    if c is None:
        return
    if isinstance(c, Pred):
        yield c
    else:
        for a in c.args:
            yield from iter_preds(a)


def conj(*conds: Cond | None) -> Cond | None:
    """AND together, flattening and dropping ``None``."""
    args: list[Cond] = []
    for c in conds:
        if c is None:
            continue
        if isinstance(c, BoolOp) and c.op == "AND":
            args.extend(c.args)
        else:
            args.append(c)
    if not args:
        return None
    return args[0] if len(args) == 1 else BoolOp("AND", args)


def negate(c: Cond) -> Cond:
    if isinstance(c, Pred) and c.op in NEGATE:
        return Pred(c.left, NEGATE[c.op], c.value)
    if isinstance(c, BoolOp) and c.op == "NOT":
        return c.args[0]
    return BoolOp("NOT", [c])


# ======================================================== canonicalisation
def _norm_val(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, (list, tuple)):
        return sorted((_norm_val(x) for x in v), key=repr)
    return v


def _canon_ref(r: FieldRef, single: bool) -> FieldRef:
    return FieldRef(None if single or r.entity is None else r.entity.lower(), r.path.lower())


def _canon_expr(e: Expr, single: bool) -> Expr:
    if isinstance(e, FieldRef):
        return _canon_ref(e, single)
    return Agg(e.func, _canon_ref(e.field, single) if e.field else None, e.distinct)


def _canon_cond(c: Cond | None, single: bool) -> Cond | None:
    if c is None:
        return None
    if isinstance(c, Pred):
        op, val = c.op, _norm_val(c.value)
        if op == "in" and isinstance(val, list) and len(val) == 1:
            op, val = "eq", val[0]
        if op == "nin" and isinstance(val, list) and len(val) == 1:
            op, val = "ne", val[0]
        if op in UNARY_OPS:
            val = None
        return Pred(_canon_expr(c.left, single), op, val)
    if c.op == "NOT":
        inner = _canon_cond(c.args[0], single)
        if isinstance(inner, Pred) and inner.op in NEGATE:
            return Pred(inner.left, NEGATE[inner.op], inner.value)
        if isinstance(inner, BoolOp) and inner.op == "NOT":
            return inner.args[0]
        return BoolOp("NOT", [inner])  # type: ignore[list-item]
    args: list[Cond] = []
    for a in c.args:
        ca = _canon_cond(a, single)
        if isinstance(ca, BoolOp) and ca.op == c.op:
            args.extend(ca.args)
        elif ca is not None:
            args.append(ca)
    # range merge is not done: "a >= 1 AND a <= 5" stays two predicates
    uniq = {repr(a): a for a in args}
    args = [uniq[k] for k in sorted(uniq)]
    if len(args) == 1:
        return args[0]
    return BoolOp(c.op, args)


def canonical(plan: Plan) -> Plan:
    single = len(plan.entities) <= 1
    p = Plan(
        entities=sorted(e.lower() for e in plan.entities) if not single else [plan.source.lower()],
        select=[_canon_expr(e, single) for e in plan.select],
        distinct=plan.distinct,
        where=_canon_cond(plan.where, single),
        group_by=sorted((_canon_ref(g, single) for g in plan.group_by), key=str),
        having=_canon_cond(plan.having, single),
        order_by=[OrderItem(_canon_expr(o.expr, single), o.desc) for o in plan.order_by],
        limit=plan.limit,
        offset=plan.offset or None,
    )
    # GROUP BY keys without any aggregate == SELECT DISTINCT keys
    if p.group_by and not p.aggregates() and p.having is None and \
            all(isinstance(e, FieldRef) for e in p.select) and set(map(repr, p.select)) <= set(map(repr, p.group_by)):
        p.select, p.distinct, p.group_by = list(p.group_by), True, []
    # projection order is irrelevant for set-based execution matching
    p.select = sorted(p.select, key=repr)
    # DISTINCT over a grouped key is redundant
    if p.group_by and p.distinct:
        p.distinct = False
    return p


COMPONENTS = ("entities", "select", "distinct", "where", "group_by", "having", "order_by", "limit", "offset")


def drop_implicit_count(p: Plan) -> Plan:
    """ES ``terms`` buckets always carry ``doc_count``: a grouped COUNT(*) in the
    projection is therefore implicit and can be dropped before comparison."""
    if p.group_by and Agg("COUNT") in p.select:
        return p.copy(select=[e for e in p.select if e != Agg("COUNT")])
    return p


def plan_diff(gold: Plan, pred: Plan, implicit_count: bool = False, lenient: bool = False) -> dict[str, bool]:
    """Per-component equality after canonicalisation (True == component correct).

    ``lenient`` follows the execution metric, so that a plan is not called wrong
    for a difference the result comparison cannot see:

    * select: extra predicted columns are allowed (gold columns a subset of the
      predicted ones; an empty predicted select returns whole documents / nodes)
    * order_by: ignored when the gold plan neither sorts nor limits (results are
      then compared as sets)
    """
    if implicit_count:
        gold, pred = drop_implicit_count(gold), drop_implicit_count(pred)
    g, p = canonical(gold), canonical(pred)
    out = {c: repr(getattr(g, c)) == repr(getattr(p, c)) for c in COMPONENTS}
    if lenient:
        if not out["select"] and g.select:
            gs, ps = {repr(e) for e in g.select}, {repr(e) for e in p.select}
            whole = not p.select and all(isinstance(e, FieldRef) for e in g.select)
            out["select"] = whole or gs <= ps
        if not out["order_by"] and not g.order_by and g.limit is None:
            out["order_by"] = True
    return out


def plans_equal(a: Plan, b: Plan, ignore: tuple[str, ...] = (), implicit_count: bool = False) -> bool:
    d = plan_diff(a, b, implicit_count)
    return all(v for k, v in d.items() if k not in ignore)


# ============================================================== features
def plan_features(plan: Plan) -> set[str]:
    """Intent-level features (used for template retrieval / diversity)."""
    f = {f"intent:{plan.intent}"}
    for p in iter_preds(plan.where):
        f.add(f"filter:{p.op}")
    if isinstance(plan.where, BoolOp):
        f.update(f"bool:{b.op}" for b in _iter_bool(plan.where))
    for a in plan.aggregates():
        f.add(f"agg:{a.func.lower()}{'_distinct' if a.distinct else ''}")
    if plan.group_by:
        f.add(f"group:{min(len(plan.group_by), 2)}")
    if plan.having is not None:
        f.add("having")
    for o in plan.order_by:
        f.add("order:agg" if isinstance(o.expr, Agg) else "order:field")
    if plan.limit is not None:
        f.add("limit")
    if plan.offset:
        f.add("offset")
    if plan.distinct:
        f.add("distinct")
    if len(plan.entities) > 1:
        f.add(f"entities:{min(len(plan.entities), 3)}")
    if not plan.select:
        f.add("select:*")
    return f


def _iter_bool(c: Cond) -> Iterator[BoolOp]:
    if isinstance(c, BoolOp):
        yield c
        for a in c.args:
            yield from _iter_bool(a)
