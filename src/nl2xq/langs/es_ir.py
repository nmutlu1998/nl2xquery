"""Elasticsearch Query DSL <-> intent plan.

Rendering decisions driven by the schema (access structure):
  * equality on ``text`` fields -> ``term`` on the ``.keyword`` sub-field
    (or ``match_phrase`` if none); on keyword/number/date -> ``term``
  * CONTAINS / STARTS WITH / ENDS WITH -> case-insensitive ``wildcard``/``prefix``
    on a keyword (sub-)field, ``match_phrase`` on text-only fields
  * fields under an ES ``nested`` mapping -> ``nested`` query / aggregation,
    predicates sharing the nested path are grouped (same-element semantics)
  * no LIMIT -> explicit large ``size`` (ES defaults to 10)
"""
from __future__ import annotations

import json
import re
from typing import Any

from nl2xq.data.schema import Schema
from nl2xq.ir.plan import (Agg, BoolOp, Cond, Expr, FieldRef, OrderItem, Plan, Pred, conj,
                           iter_preds, negate)
from nl2xq.langs.base import UnsupportedQuery
from nl2xq.langs.es import ESQuery, strip_keyword

ALL_SIZE = 10000
_METRIC = {"avg": "AVG", "sum": "SUM", "min": "MIN", "max": "MAX"}


# =============================================================== extraction
def _wildcard_pred(f: FieldRef, pat: str) -> Pred:
    core = pat.strip("*")
    if "*" in core or "?" in core:
        rx = re.escape(pat).replace(r"\*", ".*").replace(r"\?", ".")
        return Pred(f, "regex", "^" + rx + "$")
    if pat.startswith("*") and pat.endswith("*"):
        return Pred(f, "contains", core)
    if pat.endswith("*"):
        return Pred(f, "startswith", core)
    if pat.startswith("*"):
        return Pred(f, "endswith", core)
    return Pred(f, "eq", core)


def _fref(name: str) -> FieldRef:
    return FieldRef(None, strip_keyword(name))


def _clauses(x: Any) -> list:
    return x if isinstance(x, list) else [x] if x else []


def query_to_cond(q: dict | None, schema: Schema | None = None, index: str | None = None) -> Cond | None:
    if not q:
        return None
    if len(q) != 1:
        raise UnsupportedQuery("es: query object with several keys")
    (kind, body), = q.items()
    if kind == "match_all":
        return None
    if kind == "bool":
        must = [query_to_cond(c, schema, index) for c in _clauses(body.get("must")) + _clauses(body.get("filter"))]
        nots = [query_to_cond(c, schema, index) for c in _clauses(body.get("must_not"))]
        should = [query_to_cond(c, schema, index) for c in _clauses(body.get("should"))]
        parts: list[Cond | None] = list(must)
        for n in nots:
            if n is not None:
                parts.append(negate(n))
        msm = body.get("minimum_should_match")
        if should and (msm not in (None, 0, "0") or not (body.get("must") or body.get("filter"))):
            if msm not in (None, 1, "1"):
                raise UnsupportedQuery("es: minimum_should_match > 1")
            ss = [s for s in should if s is not None]
            parts.append(ss[0] if len(ss) == 1 else BoolOp("OR", ss))
        return conj(*parts)
    if kind == "constant_score":
        return query_to_cond(body.get("filter"), schema, index)
    if kind == "nested":
        return query_to_cond(body.get("query"), schema, index)
    if kind == "exists":
        return Pred(_fref(body["field"]), "notnull")
    if kind == "terms":
        (f, vals), = [(k, v) for k, v in body.items() if k != "boost"]
        return Pred(_fref(f), "in", list(vals))
    (f, spec), = body.items() if isinstance(body, dict) and len(body) == 1 else [(None, None)]
    if f is None:
        raise UnsupportedQuery(f"es: {kind} clause shape")
    val = spec.get("value", spec.get("query")) if isinstance(spec, dict) else spec
    ref = _fref(f)
    if kind == "term":
        return Pred(ref, "eq", val)
    if kind == "range":
        ops = [Pred(ref, op, v) for op, v in spec.items() if op in ("gt", "gte", "lt", "lte")]
        return conj(*ops)
    if kind in ("match", "match_phrase"):
        fld = schema.field(index, ref.path) if schema else None
        if fld is not None and not fld.text:
            return Pred(ref, "eq", val)
        if isinstance(spec, dict) and spec.get("operator", "or").lower() == "or" and kind == "match" \
                and len(str(val).split()) > 1:
            return BoolOp("OR", [Pred(ref, "contains", w) for w in str(val).split()])
        return Pred(ref, "contains", val)
    if kind == "match_phrase_prefix":
        return Pred(ref, "contains", val)
    if kind == "prefix":
        return Pred(ref, "startswith", val)
    if kind == "wildcard":
        return _wildcard_pred(ref, str(val))
    if kind == "regexp":
        # Lucene regexps are anchored: "x" means the whole term is x
        from nl2xq.langs.mql_ir import regex_to_pred
        return regex_to_pred(ref, f"^{val}$")
    raise UnsupportedQuery(f"es: query type {kind}")


_SCRIPT = re.compile(r"params\.(\w+)\s*(==|!=|>=|<=|>|<)\s*(-?[\d.]+)")
_SOP = {"==": "eq", "!=": "ne", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}


def _num(s: str) -> Any:
    return float(s) if "." in s else int(s)


def es_to_ir(q: ESQuery, schema: Schema | None = None) -> Plan:
    if not q.index and schema is not None and len(schema.entities) == 1:
        q = ESQuery(next(iter(schema.entities)), q.endpoint, q.body)  # bare body
    if not q.index or "," in q.index:
        raise UnsupportedQuery("es: query must target exactly one index")
    b = q.body
    plan = Plan([q.index])
    plan.where = query_to_cond(b.get("query"), schema, q.index)
    if q.endpoint == "_count":
        plan.select = [Agg("COUNT")]
        return plan
    aggs = b.get("aggs") or b.get("aggregations")
    if aggs:
        # hits returned alongside aggregations (no ``size: 0``) are treated as
        # incidental: the answer is read from the aggregations, as
        # ``response_to_rows`` does
        _aggs_to_plan(aggs, plan)
        return plan
    if b.get("size") == 0:
        plan.select = [Agg("COUNT")]
        return plan
    src = b.get("_source")
    if isinstance(src, list):
        plan.select = [_fref(f) for f in src]
    elif isinstance(src, str):
        plan.select = [_fref(src)]
    elif isinstance(src, dict) and src.get("includes"):
        plan.select = [_fref(f) for f in src["includes"]]
    if "collapse" in b:
        fld = _fref(b["collapse"]["field"])
        plan.select, plan.distinct = [fld], True
    for item in _clauses(b.get("sort")):
        if isinstance(item, str):
            if item != "_score":
                plan.order_by.append(OrderItem(_fref(item)))
            continue
        (f, spec), = item.items()
        if f == "_score":
            continue
        order = spec if isinstance(spec, str) else spec.get("order", "asc")
        plan.order_by.append(OrderItem(_fref(f), order == "desc"))
    size = b.get("size")
    plan.limit = size if size is not None and size < ALL_SIZE else None
    plan.offset = b.get("from") or None
    return plan


def _aggs_to_plan(aggs: dict, plan: Plan) -> None:
    names: dict[str, Expr] = {}
    metrics: list[Agg] = []
    pending_order: list[tuple[str, bool]] = []
    having: list[Cond] = []
    bucket_sort: dict | None = None

    def metric(t: str, body: dict) -> Agg:
        f = _fref(body["field"])
        if t in _METRIC:
            return Agg(_METRIC[t], f)
        if t == "cardinality":
            return Agg("COUNT", f, True)
        if t == "value_count":
            return Agg("COUNT", f)
        raise UnsupportedQuery(f"es: aggregation {t}")

    def visit(level: dict, depth: int) -> None:
        nonlocal bucket_sort
        buckets = []
        for name, spec in level.items():
            types = [k for k in spec if k not in ("aggs", "aggregations", "meta")]
            t = types[0]
            body = spec[t]
            sub = spec.get("aggs") or spec.get("aggregations") or {}
            if t in ("nested", "reverse_nested"):
                visit(sub, depth)
            elif t == "terms":
                buckets.append((name, body, sub))
            elif t in ("avg", "sum", "min", "max", "cardinality", "value_count"):
                a = metric(t, body)
                names[name] = a
                metrics.append(a)
            elif t == "bucket_selector":
                bp = body["buckets_path"]
                src = body["script"] if isinstance(body["script"], str) else body["script"].get("source", "")
                if "||" in src:
                    raise UnsupportedQuery("es: OR in bucket_selector")
                for part in src.split("&&"):
                    m = _SCRIPT.search(part)
                    if not m:
                        raise UnsupportedQuery("es: bucket_selector script")
                    path = bp[m[1]]
                    having.append(Pred(Agg("COUNT") if path == "_count" else ("ref", path), _SOP[m[2]], _num(m[3])))  # type: ignore[arg-type]
            elif t == "bucket_sort":
                bucket_sort = body
            else:
                raise UnsupportedQuery(f"es: aggregation {t}")
        if len(buckets) > 1:
            raise UnsupportedQuery("es: sibling bucket aggregations")
        if buckets:
            name, body, sub = buckets[0]
            key = _fref(body["field"])
            plan.group_by.append(key)
            names[name] = key
            order = body.get("order")
            for o in _clauses(order):
                (k, d), = o.items()
                pending_order.append((k, d == "desc"))
            size = body.get("size")
            if size is not None and size < ALL_SIZE and depth == 0:
                if order is None and size >= 100:
                    pass
                else:
                    plan.limit = size
                    if order is None:
                        pending_order.append(("_count", True))
            if body.get("min_doc_count", 1) > 1:
                having.append(Pred(Agg("COUNT"), "gte", body["min_doc_count"]))
            visit(sub, depth + 1)

    visit(aggs, 0)
    if plan.group_by:
        plan.select = list(plan.group_by) + metrics
    else:
        plan.select = metrics
    for k, desc in pending_order:
        if k == "_count":
            e: Expr = Agg("COUNT")
        elif k == "_key":
            e = plan.group_by[-1]
        else:
            e = names.get(k.split(">")[0].split(".")[0])  # type: ignore[assignment]
            if e is None:
                raise UnsupportedQuery(f"es: order by unknown {k}")
        plan.order_by.append(OrderItem(e, desc))
    if bucket_sort:
        for s in _clauses(bucket_sort.get("sort")):
            (k, d), = s.items() if isinstance(s, dict) else [(s, "asc")]
            d = d if isinstance(d, str) else d.get("order", "asc")
            e = Agg("COUNT") if k == "_count" else names[k.split(".")[0]]
            plan.order_by = [OrderItem(e, d == "desc")]
        if "size" in bucket_sort:
            plan.limit = bucket_sort["size"]
        if bucket_sort.get("from"):
            plan.offset = bucket_sort["from"]
    hv: list[Cond] = []
    for p in having:
        if isinstance(p.left, tuple):
            e = names.get(p.left[1].split(".")[0])
            if e is None:
                raise UnsupportedQuery("es: bucket path")
            p = Pred(e, p.op, p.value)
        hv.append(p)
    plan.having = conj(*hv)
    if Agg("COUNT") in [p.left for p in iter_preds(plan.having)] + [o.expr for o in plan.order_by] \
            and Agg("COUNT") not in plan.select and plan.group_by:
        plan.select.append(Agg("COUNT"))


# ================================================================= render
class _R:
    def __init__(self, schema: Schema | None, index: str):
        self.schema, self.index = schema, index

    def fld(self, path: str):
        return self.schema.field(self.index, path) if self.schema else None

    def exact(self, path: str) -> str:
        """Field name usable for exact match / sort / terms aggregation."""
        f = self.fld(path)
        if f is None:
            return path
        if f.text:
            return f"{path}.{f.keyword_subfield}" if f.keyword_subfield else path
        return path

    def nested_of(self, path: str) -> str | None:
        f = self.fld(path)
        return f.es_nested if f else None

    def is_text_only(self, path: str) -> bool:
        f = self.fld(path)
        return bool(f and f.text and not f.keyword_subfield)

    # ---------------------------------------------------------- queries
    def pred(self, p: Pred) -> dict:
        if not isinstance(p.left, FieldRef):
            raise UnsupportedQuery("es: aggregate in WHERE")
        path, op, v = p.left.path, p.op, p.value
        ex = self.exact(path)
        if op == "eq":
            if self.is_text_only(path):
                return {"match_phrase": {path: v}}
            return {"term": {ex: v}}
        if op == "ne":
            return {"bool": {"must_not": [self.pred(Pred(p.left, "eq", v))]}}
        if op in ("gt", "gte", "lt", "lte"):
            return {"range": {path: {op: v}}}
        if op == "in":
            return {"terms": {ex: list(v)}}
        if op == "nin":
            return {"bool": {"must_not": [{"terms": {ex: list(v)}}]}}
        if op == "null":
            return {"bool": {"must_not": [{"exists": {"field": path}}]}}
        if op == "notnull":
            return {"exists": {"field": path}}
        if self.is_text_only(path):
            if op in ("contains", "startswith", "endswith"):
                return {"match_phrase": {path: v}}
            raise UnsupportedQuery("es: regex on text-only field")
        if op == "contains":
            return {"wildcard": {ex: {"value": f"*{_wesc(v)}*", "case_insensitive": True}}}
        if op == "startswith":
            return {"prefix": {ex: {"value": v, "case_insensitive": True}}}
        if op == "endswith":
            return {"wildcard": {ex: {"value": f"*{_wesc(v)}", "case_insensitive": True}}}
        if op == "regex":
            rx = str(v)
            rx = rx[1:] if rx.startswith("^") else ".*" + rx
            rx = rx[:-1] if rx.endswith("$") else rx + ".*"
            return {"regexp": {ex: {"value": rx}}}
        raise UnsupportedQuery(op)

    def wrap(self, path: str, q: dict) -> dict:
        n = self.nested_of(path)
        return {"nested": {"path": n, "query": q}} if n else q

    def cond(self, c: Cond) -> dict:
        if isinstance(c, Pred):
            q = self.pred(c)
            return self.wrap(c.left.path, q) if isinstance(c.left, FieldRef) else q  # type: ignore[union-attr]
        if c.op == "NOT":
            return {"bool": {"must_not": [self.cond(c.args[0])]}}
        if c.op == "OR":
            return {"bool": {"should": [self.cond(a) for a in c.args], "minimum_should_match": 1}}
        groups: dict[str, list[Pred]] = {}
        out: list[dict] = []
        for a in c.args:
            if isinstance(a, Pred) and isinstance(a.left, FieldRef) and self.nested_of(a.left.path):
                groups.setdefault(self.nested_of(a.left.path), []).append(a)  # type: ignore[arg-type]
            else:
                out.append(self.cond(a))
        for path, ps in groups.items():
            inner = self.pred(ps[0]) if len(ps) == 1 else {"bool": {"filter": [self.pred(p) for p in ps]}}
            out.append({"nested": {"path": path, "query": inner}})
        return {"bool": {"filter": out}}


def _wesc(v: Any) -> str:
    return re.sub(r"([*?\\])", r"\\\1", str(v))


def _aname(e: Expr) -> str:
    if isinstance(e, FieldRef):
        return "by_" + e.path.replace(".", "_")
    if e.field is None:
        return "count"
    return f"{e.func.lower()}{'_distinct' if e.distinct else ''}_{e.field.path.replace('.', '_')}"


def render_es(plan: Plan, schema: Schema | None) -> str:
    if len(plan.entities) > 1:
        raise UnsupportedQuery("es render: one index per query")
    r = _R(schema, plan.source)
    body: dict[str, Any] = {}
    if plan.where is not None:
        body["query"] = r.cond(plan.where)
    aggs = plan.aggregates()
    if not aggs and not plan.group_by:
        if plan.distinct:
            plan = plan.copy(group_by=[e for e in plan.select if isinstance(e, FieldRef)], distinct=False)
        else:
            if plan.select:
                body["_source"] = [e.path for e in plan.select]  # type: ignore[union-attr]
            if plan.order_by:
                body["sort"] = [{r.exact(o.expr.path): {"order": "desc" if o.desc else "asc"}}  # type: ignore[union-attr]
                                for o in plan.order_by]
            body["size"] = plan.limit if plan.limit is not None else ALL_SIZE - (plan.offset or 0)
            if plan.offset:
                body["from"] = plan.offset
            return ESQuery(plan.source, "_search", body).to_console()
    if not plan.group_by:
        if plan.select == [Agg("COUNT")] and plan.having is None:
            return ESQuery(plan.source, "_count", body).to_console()
        if any(a.field is None for a in aggs):
            raise UnsupportedQuery("es: COUNT(*) mixed with other global aggregates")
        body["size"] = 0
        body["aggs"] = _metric_aggs(aggs, r, None)
        return ESQuery(plan.source, "_search", body).to_console()
    # ---------------------------------------------------- grouped
    body["size"] = 0
    if plan.offset:
        raise UnsupportedQuery("es: OFFSET on groups")
    metrics = [a for a in aggs if a.field is not None]
    leaf_sub = _metric_aggs(metrics, r, None)
    # HAVING -> bucket_selector, ORDER BY -> terms order
    if plan.having is not None:
        bp, conds = {}, []

        def sc(c: Cond) -> str:
            if isinstance(c, Pred):
                if isinstance(c.left, FieldRef):
                    raise UnsupportedQuery("es: HAVING on group key")
                v = f"v{len(bp)}"
                bp[v] = "_count" if c.left.field is None else _aname(c.left)
                sym = {"eq": "==", "ne": "!=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}.get(c.op)
                if sym is None:
                    raise UnsupportedQuery("es: HAVING operator")
                return f"params.{v} {sym} {c.value}"
            if c.op == "AND":
                return " && ".join(sc(a) for a in c.args)
            if c.op == "OR":
                return "(" + " || ".join(sc(a) for a in c.args) + ")"
            raise UnsupportedQuery("es: NOT in HAVING")
        leaf_sub["having"] = {"bucket_selector": {"buckets_path": bp, "script": sc(plan.having)}}
    order = []
    for o in plan.order_by:
        d = "desc" if o.desc else "asc"
        if isinstance(o.expr, FieldRef):
            if o.expr != plan.group_by[-1]:
                raise UnsupportedQuery("es: ORDER BY on outer group key")
            order.append({"_key": d})
        elif o.expr.field is None:
            order.append({"_count": d})
        else:
            order.append({_aname(o.expr): d})
    if len(plan.group_by) > 1 and (order or plan.limit is not None):
        raise UnsupportedQuery("es: ordering/limit across multi-level groups")
    tree: dict = leaf_sub
    for i, g in enumerate(reversed(plan.group_by)):
        terms: dict[str, Any] = {"field": r.exact(g.path)}
        innermost = i == 0
        terms["size"] = plan.limit if innermost and plan.limit is not None and plan.having is None else ALL_SIZE
        if innermost and order:
            terms["order"] = order if len(order) > 1 else order[0]
        spec: dict[str, Any] = {"terms": terms}
        if tree:
            spec["aggs"] = tree
        nested = r.nested_of(g.path)
        if nested:
            # root-level metrics inside a nested bucket need reverse_nested
            if any(r.nested_of(m.field.path) != nested for m in metrics if m.field is not None):
                spec["aggs"] = {"root": {"reverse_nested": {}, "aggs": leaf_sub}} if innermost else tree
            spec = {"nested": {"path": nested}, "aggs": {_aname(g): spec}}
            tree = {"nest_" + _aname(g): spec}
        else:
            tree = {_aname(g): spec}
    if plan.having is not None and plan.limit is not None:
        # limit after filtering: bucket_sort keeps the terms order
        inner = _innermost(tree)
        inner.setdefault("aggs", {})["top"] = {"bucket_sort": {"size": plan.limit}}
    body["aggs"] = tree
    return ESQuery(plan.source, "_search", body).to_console()


def _innermost(tree: dict) -> dict:
    spec = next(iter(tree.values()))
    while True:
        if "nested" in spec:
            spec = next(iter(spec["aggs"].values()))
            continue
        sub = {k: v for k, v in spec.get("aggs", {}).items() if "terms" in v or "nested" in v}
        if not sub:
            return spec
        spec = next(iter(sub.values()))


def _metric_aggs(aggs: list[Agg], r: _R, scope: str | None) -> dict:
    out: dict[str, Any] = {}
    for a in aggs:
        if a.field is None:
            continue
        if a.func == "COUNT":
            t = "cardinality" if a.distinct else "value_count"
            m = {t: {"field": r.exact(a.field.path)}}
        else:
            m = {a.func.lower(): {"field": a.field.path}}
        nested = r.nested_of(a.field.path)
        if nested and nested != scope:
            out["nest_" + _aname(a)] = {"nested": {"path": nested}, "aggs": {_aname(a): m}}
        else:
            out[_aname(a)] = m
    return out


def dumps(q: ESQuery) -> str:
    return json.dumps(q.body)
