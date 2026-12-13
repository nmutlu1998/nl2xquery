"""Cypher <-> intent plan.

Extraction keeps entities (node labels), filters, grouping/aggregation, ordering
and top-k; relationship patterns are access structure and are dropped (the
renderer rebuilds them with :meth:`Schema.relation_path`).  Outside the grammar
(-> :class:`UnsupportedQuery`): OPTIONAL MATCH, variable-length paths,
relationship properties, self-joins (two variables with one label), CALL /
UNION, list functions such as ``collect``, parameters.
"""
from __future__ import annotations

import re
from typing import Any

from nl2xq.data.schema import Schema
from nl2xq.ir.plan import (Agg, BoolOp, Cond, Expr, FieldRef, OrderItem, Plan, Pred, conj,
                           negate)
from nl2xq.langs.base import UnsupportedQuery
from nl2xq.langs.cypher import Match, Path, Projection, RawClause, Unwind
from nl2xq.langs.mql_ir import regex_to_pred

_CMP = {"=": "eq", "<>": "ne", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte",
        "STARTS WITH": "startswith", "ENDS WITH": "endswith", "CONTAINS": "contains"}
_FLIP = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte", "eq": "eq", "ne": "ne"}
_AGGF = {"count": "COUNT", "sum": "SUM", "avg": "AVG", "min": "MIN", "max": "MAX"}
_TRANSPARENT = {"tolower", "toupper", "trim", "ltrim", "rtrim"}


class _Ctx:
    def __init__(self, schema: Schema | None):
        self.schema = schema
        self.var_label: dict[str, str] = {}
        self.entities: list[str] = []
        self.alias: dict[str, Any] = {}       # alias -> Expr | ('node', label)
        self.list_alias: dict[str, FieldRef] = {}   # UNWIND n.p AS x

    def add_entity(self, label: str, var: str | None) -> None:
        if var:
            if var in self.var_label and self.var_label[var] != label:
                raise UnsupportedQuery("cypher: variable with several labels")
            for v, lab in self.var_label.items():
                if lab == label and v != var:
                    raise UnsupportedQuery("cypher: self-join (same label twice)")
            self.var_label[var] = label
        if label not in self.entities:
            self.entities.append(label)
        elif not var:
            pass


def _infer_label(schema: Schema | None, rel_types: list[str], other: str | None, side: str) -> str | None:
    if schema is None or not rel_types:
        return None
    cands = set()
    for r in schema.relations:
        if r.type not in rel_types:
            continue
        if side == "target" and (other is None or r.source == other):
            cands.add(r.target)
        if side == "source" and (other is None or r.target == other):
            cands.add(r.source)
        if side == "any" and (other is None or other in (r.source, r.target)):
            cands.add(r.target if r.source == other else r.source)
    return cands.pop() if len(cands) == 1 else None


def _visit_path(p: Path, ctx: _Ctx, conds: list[Cond | None]) -> None:
    if p.var or p.func:
        raise UnsupportedQuery("cypher: named/shortest paths")
    nodes, rels = p.nodes, p.rels
    labels: list[str | None] = []
    for n in nodes:
        if len(n.labels) > 1:
            raise UnsupportedQuery("cypher: multiple labels")
        lab = n.labels[0] if n.labels else (ctx.var_label.get(n.var) if n.var else None)
        labels.append(lab)
    for i, r in enumerate(rels):
        if r.varlen is not None:
            raise UnsupportedQuery("cypher: variable-length relationship")
        if r.props:
            raise UnsupportedQuery("cypher: relationship properties")
        if r.var:
            ctx.alias[r.var] = ("rel", r.types)
    # infer missing labels from relationship types (two passes for chains)
    for _ in range(2):
        for i, r in enumerate(rels):
            a, b = i, i + 1
            if r.direction == "->":
                src, dst = a, b
            elif r.direction == "<-":
                src, dst = b, a
            else:
                src, dst = a, b
            if labels[dst] is None and labels[src] is not None:
                labels[dst] = _infer_label(ctx.schema, r.types, labels[src],
                                           "target" if r.direction != "-" else "any")
            if labels[src] is None and labels[dst] is not None:
                labels[src] = _infer_label(ctx.schema, r.types, labels[dst],
                                           "source" if r.direction != "-" else "any")
    for n, lab in zip(nodes, labels):
        if lab is None:
            if n.var or n.props:
                raise UnsupportedQuery("cypher: cannot resolve node label")
            continue
        ctx.add_entity(lab, n.var)
        for k, v in n.props.items():
            if k == "$where":
                conds.append(_cond(v, ctx))
            elif k == "$param":
                raise UnsupportedQuery("cypher: parameter map")
            else:
                conds.append(Pred(FieldRef(lab, k), "eq", _value(v)))


def _value(e: Any) -> Any:
    if e[0] == "lit":
        return e[1]
    if e[0] == "list":
        return [_value(x) for x in e[1]]
    if e[0] == "fn" and e[1].lower() in ("date", "datetime", "localdatetime") and len(e[3]) == 1:
        return _value(e[3][0])
    if e[0] == "fn" and e[1].lower() in _TRANSPARENT and len(e[3]) == 1:
        return _value(e[3][0])
    if e[0] == "neg":
        return -_value(e[1])
    raise UnsupportedQuery(f"cypher: non-literal value {e[0]}")


def _is_value(e: Any) -> bool:
    try:
        _value(e)
        return True
    except UnsupportedQuery:
        return False


def _field(e: Any, ctx: _Ctx) -> Expr:
    if e[0] == "fn" and e[1].lower() in _TRANSPARENT and len(e[3]) == 1:
        return _field(e[3][0], ctx)
    if e[0] == "prop" and e[1][0] == "var":
        var = e[1][1]
        if var in ctx.var_label:
            return FieldRef(ctx.var_label[var], e[2])
        a = ctx.alias.get(var)
        if isinstance(a, tuple) and a[0] == "node":
            return FieldRef(a[1], e[2])
        raise UnsupportedQuery(f"cypher: property of unknown variable {var}")
    if e[0] == "var":
        name = e[1]
        if name in ctx.list_alias:
            return ctx.list_alias[name]
        a = ctx.alias.get(name)
        if isinstance(a, (FieldRef, Agg)):
            return a
        raise UnsupportedQuery(f"cypher: bare variable {name} in expression")
    if e[0] == "fn" and e[1].lower() in _AGGF:
        return _agg(e, ctx)
    raise UnsupportedQuery(f"cypher: expression {e[0]}")


def _agg(e: Any, ctx: _Ctx) -> Agg:
    _, name, distinct, args = e
    func = _AGGF[name.lower()]
    if len(args) != 1:
        raise UnsupportedQuery("cypher: aggregate arity")
    a = args[0]
    if a[0] == "star":
        return Agg("COUNT")
    if a[0] == "var" and (a[1] in ctx.var_label or (isinstance(ctx.alias.get(a[1]), tuple))):
        if func != "COUNT":
            raise UnsupportedQuery("cypher: aggregate over node")
        return Agg("COUNT")
    f = _field(a, ctx)
    if not isinstance(f, FieldRef):
        raise UnsupportedQuery("cypher: nested aggregate")
    return Agg(func, f, bool(distinct))


def _cond(e: Any, ctx: _Ctx) -> Cond:
    kind = e[0]
    if kind == "bin" and e[1] in ("AND", "OR"):
        a, b = _cond(e[2], ctx), _cond(e[3], ctx)
        args: list[Cond] = []
        for x in (a, b):
            args.extend(x.args if isinstance(x, BoolOp) and x.op == e[1] else [x])
        return BoolOp(e[1], args)
    if kind == "not":
        return negate(_cond(e[1], ctx))
    if kind == "isnull":
        return Pred(_field(e[1], ctx), "notnull" if e[2] else "null")
    if kind == "bin" and e[1] == "IN":
        l, r = e[2], e[3]
        if _is_value(l) and not _is_value(r):      # 'x' IN n.genres  -> array membership
            return Pred(_field(r, ctx), "eq", _value(l))
        return Pred(_field(l, ctx), "in", _value(r))
    if kind == "bin" and e[1] == "=~":
        pat = str(_value(e[3]))
        pat = re.sub(r"^\(\?i\)", "", pat)
        core = pat
        if core.startswith(".*") and core.endswith(".*"):
            core = core[2:-2]
        elif core.startswith(".*"):
            core = core[2:] + "$"
        elif core.endswith(".*"):
            core = "^" + core[:-2]
        else:
            core = "^" + core + "$"
        return regex_to_pred(_field(e[2], ctx), core)  # type: ignore[arg-type]
    if kind == "bin" and e[1] in _CMP:
        op = _CMP[e[1]]
        l, r = e[2], e[3]
        if _is_value(r):
            return Pred(_field(l, ctx), op, _value(r))
        if _is_value(l) and op in _FLIP:
            return Pred(_field(r, ctx), _FLIP[op], _value(l))
        raise UnsupportedQuery("cypher: comparison between properties")
    if kind in ("pattern", "exists_sub", "count_sub"):
        raise UnsupportedQuery("cypher: pattern predicate")
    if kind == "fn" and e[1].lower() == "exists" and len(e[3]) == 1 and e[3][0][0] == "prop":
        return Pred(_field(e[3][0], ctx), "notnull")
    raise UnsupportedQuery(f"cypher: condition {kind}")


def _int(e: Any) -> int:
    v = _value(e)
    if not isinstance(v, int):
        raise UnsupportedQuery("cypher: non-integer SKIP/LIMIT")
    return v


def cypher_to_ir(clauses: list[Any], schema: Schema | None = None) -> Plan:
    ctx = _Ctx(schema)
    where: list[Cond | None] = []
    having: list[Cond | None] = []
    plan = Plan([])
    group_keys: list[FieldRef] | None = None
    node_group_vars: set[str] = set()
    seen_return = False
    for c in clauses:
        if seen_return:
            raise UnsupportedQuery("cypher: clauses after RETURN (UNION?)")
        if isinstance(c, RawClause):
            raise UnsupportedQuery(f"cypher: {c.name} clause")
        if isinstance(c, Match):
            if c.optional:
                raise UnsupportedQuery("cypher: OPTIONAL MATCH")
            if group_keys is not None:
                raise UnsupportedQuery("cypher: MATCH after aggregation")
            for p in c.patterns:
                _visit_path(p, ctx, where)
            if c.where is not None:
                where.append(_cond(c.where, ctx))
        elif isinstance(c, Unwind):
            f = _field(c.expr, ctx)
            if not isinstance(f, FieldRef):
                raise UnsupportedQuery("cypher: UNWIND of non-property")
            ctx.list_alias[c.alias] = f
        elif isinstance(c, Projection):
            if c.star:
                raise UnsupportedQuery("cypher: WITH/RETURN *")
            items: list[tuple[str, Any]] = []
            has_agg = False
            for e, alias in c.items:
                a_var = ctx.alias.get(e[1]) if e[0] == "var" else None
                if isinstance(a_var, tuple) and a_var[0] == "rel" and e[1] not in ctx.var_label:
                    raise UnsupportedQuery("cypher: relationship variable in WITH/RETURN")
                if e[0] == "var" and (e[1] in ctx.var_label or isinstance(a_var, tuple)):
                    lab = ctx.var_label.get(e[1]) or ctx.alias[e[1]][1]
                    if c.kind == "with":
                        ctx.alias[alias or e[1]] = ("node", lab)
                        if alias and alias != e[1]:
                            ctx.var_label[alias] = lab
                        node_group_vars.add(alias or e[1])
                        continue
                    items.append(("node", lab))
                    continue
                x = _field(e, ctx)
                has_agg |= isinstance(x, Agg) and e[0] == "fn"
                if alias:
                    ctx.alias[alias] = x
                items.append(("expr", x))
            exprs = [x for k, x in items if k == "expr"]
            if c.kind == "with":
                if has_agg:
                    if group_keys is not None:
                        raise UnsupportedQuery("cypher: two aggregation stages")
                    group_keys = [x for x in exprs if isinstance(x, FieldRef)]
                    if c.where is not None:
                        having.append(_cond(c.where, ctx))
                else:
                    if c.where is not None:
                        (having if group_keys is not None else where).append(_cond(c.where, ctx))
                plan.distinct |= c.distinct
            else:
                seen_return = True
                if any(k == "node" for k, _ in items):
                    if len(items) == 1 and len(set(ctx.entities)) >= 1:
                        lab = items[0][1]
                        if len(ctx.entities) > 1 or group_keys:
                            raise UnsupportedQuery("cypher: returning whole nodes in a multi-entity query")
                        exprs = []
                        plan.entities = [lab]
                    else:
                        raise UnsupportedQuery("cypher: returning nodes")
                plan.select = exprs
                plan.distinct |= c.distinct
                aggs_now = any(isinstance(x, Agg) for x in exprs)
                if group_keys is not None:
                    gk = list(group_keys)
                    # node group vars are refined to the properties returned
                    gk += [x for x in exprs if isinstance(x, FieldRef) and x not in gk]
                    plan.group_by = gk
                elif aggs_now:
                    plan.group_by = [x for x in exprs if isinstance(x, FieldRef)]
            if c.order:
                plan.order_by = []
                for e, desc in c.order:
                    plan.order_by.append(OrderItem(_field(e, ctx), desc))
            if c.skip is not None:
                plan.offset = _int(c.skip)
            if c.limit is not None:
                plan.limit = _int(c.limit)
    if not seen_return:
        raise UnsupportedQuery("cypher: no RETURN")
    plan.entities = plan.entities or ctx.entities
    if not plan.entities:
        raise UnsupportedQuery("cypher: no labelled node")
    if plan.group_by and not any(isinstance(x, Agg) for x in plan.select) and not having:
        # WITH grouping whose aggregates are not returned
        pass
    plan.where = conj(*where)
    plan.having = conj(*having)
    if len(set(ctx.entities)) > len(plan.entities):
        plan.entities = ctx.entities
    if len(plan.entities) == 1:
        plan = _strip(plan)
    return plan


def _strip(p: Plan) -> Plan:
    from nl2xq.ir.grammar import _strip_entity
    return _strip_entity(p)


# ================================================================= render
def _lit(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_lit(x) for x in v) + "]"
    if isinstance(v, (int, float)):
        return repr(v)
    return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _name(s: str) -> str:
    return s if re.fullmatch(r"[A-Za-z_]\w*", s) else f"`{s}`"


def render_cypher(plan: Plan, schema: Schema | None) -> str:
    ents = plan.entities
    var: dict[str, str] = {}
    for lab in ents:
        base = (re.sub(r"\W", "", lab)[:1] or "n").lower()
        v, k = base, 1
        while v in var.values():
            k += 1
            v = f"{base}{k}"
        var[lab] = v
    patterns: list[str] = []
    if len(ents) == 1:
        patterns.append(f"({var[ents[0]]}:{_name(ents[0])})")
    else:
        if schema is None:
            raise UnsupportedQuery("cypher render: schema needed for multi-entity plans")
        placed = [ents[0]]
        first = True
        for lab in ents[1:]:
            best = None
            for src in placed:
                path = schema.relation_path(src, lab)
                if path is not None and (best is None or len(path) < len(best[1])):
                    best = (src, path)
            if best is None:
                raise UnsupportedQuery(f"cypher render: no relationship path to {lab}")
            src, path = best
            cur = src
            s = f"({var[src]}:{_name(src)})" if first else f"({var[src]})"
            first = False
            for rel in path:
                nxt = rel.target if rel.source == cur else rel.source
                arrow_l, arrow_r = ("-", "->") if rel.source == cur else ("<-", "-")
                node = f"({var[nxt]}:{_name(nxt)})" if nxt in var and nxt not in placed else \
                    f"({var[nxt]})" if nxt in var else f"(:{_name(nxt)})"
                if nxt in var and nxt not in placed:
                    placed.append(nxt)
                s += f"{arrow_l}[:{_name(rel.type)}]{arrow_r}{node}"
                cur = nxt
            if lab not in placed:
                placed.append(lab)
            patterns.append(s)

    def ref(r: FieldRef) -> str:
        lab = r.entity or ents[0]
        return f"{var.get(lab, var[ents[0]])}.{_name(r.path)}"

    def is_array(r: FieldRef) -> bool:
        f = schema.field(r.entity or ents[0], r.path) if schema else None
        return bool(f and f.array)

    def expr(e: Expr) -> str:
        if isinstance(e, FieldRef):
            return ref(e)
        if e.field is None:
            return "count(*)"
        return f"{e.func.lower()}({'DISTINCT ' if e.distinct else ''}{ref(e.field)})"

    def cond(c: Cond, keymap: dict[str, str] | None = None) -> str:
        if isinstance(c, Pred):
            lhs = keymap[repr(c.left)] if keymap and repr(c.left) in keymap else expr(c.left)
            op, v = c.op, c.value
            if op == "eq" and isinstance(c.left, FieldRef) and is_array(c.left):
                return f"{_lit(v)} IN {lhs}"
            if op in ("eq", "ne", "gt", "gte", "lt", "lte"):
                sym = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
                return f"{lhs} {sym} {_lit(v)}"
            if op == "in":
                return f"{lhs} IN {_lit(v)}"
            if op == "nin":
                return f"NOT {lhs} IN {_lit(v)}"
            if op in ("contains", "startswith", "endswith"):
                kw = {"contains": "CONTAINS", "startswith": "STARTS WITH", "endswith": "ENDS WITH"}[op]
                return f"toLower({lhs}) {kw} toLower({_lit(v)})"
            if op == "regex":
                rx = str(v)
                rx = rx[1:] if rx.startswith("^") else ".*" + rx
                rx = rx[:-1] if rx.endswith("$") else rx + ".*"
                return f"{lhs} =~ {_lit(rx)}"
            if op == "null":
                return f"{lhs} IS NULL"
            if op == "notnull":
                return f"{lhs} IS NOT NULL"
            raise UnsupportedQuery(op)
        if c.op == "NOT":
            return f"NOT ({cond(c.args[0], keymap)})"
        return "(" + f" {c.op} ".join(cond(a, keymap) for a in c.args) + ")"

    out = "MATCH " + ", ".join(patterns)
    if plan.where is not None:
        w = cond(plan.where)
        out += " WHERE " + (w[1:-1] if w.startswith("(") and w.endswith(")") and isinstance(plan.where, BoolOp)
                            and plan.where.op != "NOT" else w)
    # aliases
    aliases: dict[str, str] = {}

    def alias(e: Expr) -> str:
        k = repr(e)
        if k not in aliases:
            if isinstance(e, FieldRef):
                a = re.sub(r"\W", "_", e.path) if len(ents) == 1 else re.sub(r"\W", "_", f"{e.entity}_{e.path}")
            elif e.field is None:
                a = "count"
            else:
                a = f"{e.func.lower()}_{re.sub(r'\W', '_', e.field.path)}".replace(".", "_")
            base, i = a, 1
            while a in aliases.values():
                i += 1
                a = f"{base}{i}"
            aliases[k] = a
        return aliases[k]

    select = list(plan.select)
    aggs = plan.aggregates()
    if not select:
        if len(ents) > 1 or aggs:
            raise UnsupportedQuery("cypher render: SELECT * over several entities")
        ret = f"RETURN {'DISTINCT ' if plan.distinct else ''}{var[ents[0]]}"
        if plan.order_by:
            ret += " ORDER BY " + ", ".join(f"{expr(o.expr)}{' DESC' if o.desc else ''}" for o in plan.order_by)
        out += " " + ret
    else:
        if plan.having is not None or any(a not in select for a in aggs) or \
                any(g not in select for g in plan.group_by):
            keys = list(plan.group_by) + [e for e in select if isinstance(e, FieldRef) and e not in plan.group_by]
            items = [f"{expr(k)} AS {alias(k)}" for k in keys] + [f"{expr(a)} AS {alias(a)}" for a in aggs]
            out += " WITH " + ", ".join(items)
            km = {repr(e): alias(e) for e in keys + aggs}
            if plan.having is not None:
                h = cond(plan.having, km)
                out += " WHERE " + h
            ret_items = [alias(e) for e in select]
            ordering = [f"{alias(o.expr)}{' DESC' if o.desc else ''}" for o in plan.order_by]
        else:
            ret_items = [f"{expr(e)} AS {alias(e)}" for e in select]
            ordering = []
            for o in plan.order_by:
                ordering.append(f"{alias(o.expr) if o.expr in select else expr(o.expr)}{' DESC' if o.desc else ''}")
        out += f" RETURN {'DISTINCT ' if plan.distinct else ''}" + ", ".join(ret_items)
        if ordering:
            out += " ORDER BY " + ", ".join(ordering)
    if plan.offset:
        out += f" SKIP {plan.offset}"
    if plan.limit is not None:
        out += f" LIMIT {plan.limit}"
    return out
