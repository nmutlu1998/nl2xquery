"""SQL <-> intent plan.

``sql_to_ir`` turns Spider/WikiSQL SQL into plans (planner training targets);
join conditions are dropped because they are access structure. ``render_sql``
re-joins entities through foreign keys (used by tests and the SQL view of a
target schema).
"""
from __future__ import annotations

import re
from typing import Any

from sqlglot import exp

from nl2xq.data.schema import Schema
from nl2xq.ir.plan import Agg, BoolOp, Cond, Expr, FieldRef, OrderItem, Plan, Pred, conj
from nl2xq.langs.base import UnsupportedQuery
from nl2xq.langs.sql import parse_sql

_AGG = {exp.Count: "COUNT", exp.Sum: "SUM", exp.Avg: "AVG", exp.Min: "MIN", exp.Max: "MAX"}
_CMP = {exp.EQ: "eq", exp.NEQ: "ne", exp.GT: "gt", exp.GTE: "gte", exp.LT: "lt", exp.LTE: "lte"}
_FLIP = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte", "eq": "eq", "ne": "ne"}


class _Ctx:
    def __init__(self, tables: list[str], alias: dict[str, str], schema: Schema | None):
        self.tables, self.alias, self.schema = tables, alias, schema
        self.multi = len(set(tables)) > 1
        self.select_alias: dict[str, Expr] = {}

    def col(self, c: exp.Column) -> FieldRef:
        name = c.name
        tq = c.table
        if tq:
            table = self.alias.get(tq.lower(), tq)
        elif self.schema is not None:
            table = next((t for t in self.tables if self.schema.field(t, name) is not None), self.tables[0])
        else:
            table = self.tables[0]
        return FieldRef(table if self.multi else None, name)


def _lit(e: exp.Expression) -> Any:
    if isinstance(e, exp.Literal):
        if e.is_string:
            return e.this
        t = e.this
        return float(t) if any(c in t for c in ".eE") else int(t)
    if isinstance(e, exp.Neg) and isinstance(e.this, exp.Literal):
        return -_lit(e.this)
    if isinstance(e, exp.Boolean):
        return e.this
    if isinstance(e, exp.Null):
        return None
    if isinstance(e, exp.Paren):
        return _lit(e.this)
    raise UnsupportedQuery(f"sql: non-literal value {e.sql()}")


def _expr(e: exp.Expression, ctx: _Ctx) -> Expr:
    if isinstance(e, exp.Paren):
        return _expr(e.this, ctx)
    if isinstance(e, exp.Column):
        if not e.table and e.name in ctx.select_alias:
            return ctx.select_alias[e.name]
        return ctx.col(e)
    for cls, name in _AGG.items():
        if isinstance(e, cls):
            arg = e.this
            distinct = False
            if isinstance(arg, exp.Distinct):
                distinct = True
                if len(arg.expressions) != 1:
                    raise UnsupportedQuery("sql: multi-column DISTINCT aggregate")
                arg = arg.expressions[0]
            if isinstance(arg, exp.Star) or arg is None:
                if name != "COUNT":
                    raise UnsupportedQuery("sql: agg(*)")
                return Agg("COUNT")
            inner = _expr(arg, ctx)
            if not isinstance(inner, FieldRef):
                raise UnsupportedQuery("sql: nested aggregate")
            return Agg(name, inner, distinct)
    raise UnsupportedQuery(f"sql: unsupported expression {e.sql()[:60]}")


def _like(pattern: str) -> tuple[str, str]:
    body = pattern
    if "_" in body.strip("%"):
        return "regex", "^" + re.escape(body).replace("%", ".*").replace("_", ".") + "$"
    if body.startswith("%") and body.endswith("%") and len(body) >= 2:
        return "contains", body[1:-1]
    if body.endswith("%"):
        return "startswith", body[:-1]
    if body.startswith("%"):
        return "endswith", body[1:]
    return "eq", body


def _cond(e: exp.Expression, ctx: _Ctx) -> Cond | None:
    if isinstance(e, exp.Paren):
        return _cond(e.this, ctx)
    if isinstance(e, exp.And):
        return conj(_cond(e.left, ctx), _cond(e.right, ctx))
    if isinstance(e, exp.Or):
        a, b = _cond(e.left, ctx), _cond(e.right, ctx)
        if a is None or b is None:
            raise UnsupportedQuery("sql: join condition inside OR")
        args = []
        for x in (a, b):
            args.extend(x.args if isinstance(x, BoolOp) and x.op == "OR" else [x])
        return BoolOp("OR", args)
    if isinstance(e, exp.Not):
        inner = e.this
        if isinstance(inner, exp.Is):
            return Pred(_expr(inner.this, ctx), "notnull")
        if isinstance(inner, exp.In):
            c = _cond(inner, ctx)
            assert isinstance(c, Pred)
            return Pred(c.left, "nin", c.value)
        if isinstance(inner, exp.Like):
            c = _cond(inner, ctx)
            return BoolOp("NOT", [c]) if c else None
        c = _cond(inner, ctx)
        return BoolOp("NOT", [c]) if c else None
    if any(isinstance(x, (exp.Subquery, exp.Select)) for x in e.walk() if x is not e):
        raise UnsupportedQuery("sql: subquery")
    for cls, op in _CMP.items():
        if isinstance(e, cls):
            l, r = e.left, e.right
            if isinstance(l, exp.Column) and isinstance(r, exp.Column):
                return None  # join condition -> access structure
            try:
                return Pred(_expr(l, ctx), op, _lit(r))
            except UnsupportedQuery:
                return Pred(_expr(r, ctx), _FLIP[op], _lit(l))
    if isinstance(e, exp.In):
        if e.args.get("query"):
            raise UnsupportedQuery("sql: IN subquery")
        return Pred(_expr(e.this, ctx), "in", [_lit(x) for x in e.expressions])
    if isinstance(e, exp.Like):
        op, v = _like(str(_lit(e.expression)))
        return Pred(_expr(e.this, ctx), op, v)
    if isinstance(e, exp.Between):
        f = _expr(e.this, ctx)
        return BoolOp("AND", [Pred(f, "gte", _lit(e.args["low"])), Pred(f, "lte", _lit(e.args["high"]))])
    if isinstance(e, exp.Is):
        return Pred(_expr(e.this, ctx), "null")
    raise UnsupportedQuery(f"sql: unsupported condition {e.sql()[:60]}")


def sql_to_ir(query: str, schema: Schema | None = None) -> Plan:
    idents = None
    if schema is not None:
        idents = {f for e in schema.entities.values() for f in e.fields if "." in f or " " in f}
    tree = parse_sql(query, idents)
    if not isinstance(tree, exp.Select):
        raise UnsupportedQuery(f"sql: {type(tree).__name__} (set operations are outside the grammar)")
    tables: list[str] = []
    alias: dict[str, str] = {}
    for t in tree.find_all(exp.Table):
        if t.find_ancestor(exp.Subquery):
            raise UnsupportedQuery("sql: subquery")
        tables.append(t.name)
        if t.alias:
            alias[t.alias.lower()] = t.name
    if not tables:
        raise UnsupportedQuery("sql: no FROM")
    order = list(dict.fromkeys(tables))
    if len(order) < len(tables):
        raise UnsupportedQuery("sql: self-join")
    ctx = _Ctx(order, alias, schema)
    plan = Plan(entities=order)
    plan.distinct = bool(tree.args.get("distinct"))
    for s in tree.expressions:
        name = None
        if isinstance(s, exp.Alias):
            name, s = s.alias, s.this
        if isinstance(s, exp.Star):
            continue
        e = _expr(s, ctx)
        if name:
            ctx.select_alias[name] = e
        plan.select.append(e)
    # join ON conditions are access structure; ON filters on literals are kept
    for j in tree.args.get("joins") or []:
        on = j.args.get("on")
        if on is not None:
            plan.where = conj(plan.where, _cond(on, ctx))
    if tree.args.get("where"):
        plan.where = conj(plan.where, _cond(tree.args["where"].this, ctx))
    if tree.args.get("group"):
        for g in tree.args["group"].expressions:
            r = _expr(g, ctx)
            if not isinstance(r, FieldRef):
                raise UnsupportedQuery("sql: group by aggregate")
            plan.group_by.append(r)
    if tree.args.get("having"):
        plan.having = _cond(tree.args["having"].this, ctx)
    if tree.args.get("order"):
        for o in tree.args["order"].expressions:
            plan.order_by.append(OrderItem(_expr(o.this, ctx), bool(o.args.get("desc"))))
    if tree.args.get("limit"):
        plan.limit = int(_lit(tree.args["limit"].expression))
    if tree.args.get("offset"):
        plan.offset = int(_lit(tree.args["offset"].expression))
    return plan


# ================================================================ render
def _q(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_]\w*", name) else f'"{name}"'


def _val(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("'", "''") + "'"


def render_sql(plan: Plan, schema: Schema | None = None) -> str:
    multi = len(plan.entities) > 1

    def ref(r: FieldRef) -> str:
        return f"{_q(r.entity)}.{_q(r.path)}" if multi and r.entity else _q(r.path)

    def ex(e: Expr) -> str:
        if isinstance(e, FieldRef):
            return ref(e)
        return f"{e.func}({'DISTINCT ' if e.distinct else ''}{ref(e.field) if e.field else '*'})"

    def cond(c: Cond) -> str:
        if isinstance(c, Pred):
            l = ex(c.left)
            op = c.op
            if op in ("in", "nin"):
                return f"{l} {'NOT ' if op == 'nin' else ''}IN ({', '.join(_val(x) for x in c.value)})"
            if op == "contains":
                return f"{l} LIKE {_val('%' + str(c.value) + '%')}"
            if op == "startswith":
                return f"{l} LIKE {_val(str(c.value) + '%')}"
            if op == "endswith":
                return f"{l} LIKE {_val('%' + str(c.value))}"
            if op == "regex":
                return f"{l} REGEXP {_val(c.value)}"
            if op == "null":
                return f"{l} IS NULL"
            if op == "notnull":
                return f"{l} IS NOT NULL"
            sym = {"eq": "=", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
            return f"{l} {sym} {_val(c.value)}"
        if c.op == "NOT":
            return f"NOT ({cond(c.args[0])})"
        return "(" + f" {c.op} ".join(cond(a) for a in c.args) + ")"

    sel = ", ".join(ex(e) for e in plan.select) or "*"
    s = f"SELECT {'DISTINCT ' if plan.distinct else ''}{sel} FROM {_q(plan.entities[0])}"
    joined = {plan.entities[0]}
    for t in plan.entities[1:]:
        on = None
        if schema is not None:
            for a, b in schema.foreign_keys:
                ta, ca = a.split(".", 1)
                tb, cb = b.split(".", 1)
                if ta == t and tb in joined:
                    on = f"{_q(ta)}.{_q(ca)} = {_q(tb)}.{_q(cb)}"
                elif tb == t and ta in joined:
                    on = f"{_q(tb)}.{_q(cb)} = {_q(ta)}.{_q(ca)}"
                if on:
                    break
        if on is None:
            raise UnsupportedQuery(f"sql render: no foreign key path to {t}")
        s += f" JOIN {_q(t)} ON {on}"
        joined.add(t)
    if plan.where is not None:
        s += " WHERE " + cond(plan.where)
    if plan.group_by:
        s += " GROUP BY " + ", ".join(ref(g) for g in plan.group_by)
    if plan.having is not None:
        s += " HAVING " + cond(plan.having)
    if plan.order_by:
        s += " ORDER BY " + ", ".join(f"{ex(o.expr)} {'DESC' if o.desc else 'ASC'}" for o in plan.order_by)
    if plan.limit is not None:
        s += f" LIMIT {plan.limit}"
    if plan.offset:
        s += f" OFFSET {plan.offset}"
    return s
