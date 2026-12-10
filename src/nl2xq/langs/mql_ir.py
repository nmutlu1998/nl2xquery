"""MQL <-> intent plan.

Extraction ignores access structure (``$unwind``, ``$elemMatch`` scoping,
``$lookup`` wiring); rendering re-introduces it from the schema:
  * group/aggregate over a field inside an array -> ``$unwind`` of the array prefix
  * several predicates on the same array-of-objects prefix -> ``$elemMatch``
  * CONTAINS / STARTS WITH / ENDS WITH -> case-insensitive ``$regex``
"""
from __future__ import annotations

import re
from typing import Any

from nl2xq.data.schema import Schema
from nl2xq.ir.plan import (Agg, BoolOp, Cond, Expr, FieldRef, OrderItem, Plan, Pred, conj,
                           iter_preds, negate)
from nl2xq.langs.base import UnsupportedQuery
from nl2xq.langs.mql import MQLQuery

_CMP = {"$eq": "eq", "$ne": "ne", "$gt": "gt", "$gte": "gte", "$lt": "lt", "$lte": "lte",
        "$in": "in", "$nin": "nin"}
_ACC = {"$sum": "SUM", "$avg": "AVG", "$min": "MIN", "$max": "MAX"}
_META = re.compile(r"[.^$*+?()\[\]{}|\\]")


# =============================================================== extraction
def regex_to_pred(field: FieldRef, pattern: str) -> Pred:
    """Map a regex to the most specific text intent."""
    p = pattern
    starts, ends = p.startswith("^"), p.endswith("$") and not p.endswith("\\$")
    core = p[1 if starts else 0: len(p) - (1 if ends else 0)]
    core_lit = re.sub(r"\\(.)", r"\1", core)
    if _META.search(re.sub(r"\\.", "", core)) is None:
        if starts and ends:
            return Pred(field, "eq", core_lit)
        if starts:
            return Pred(field, "startswith", core_lit)
        if ends:
            return Pred(field, "endswith", core_lit)
        return Pred(field, "contains", core_lit)
    if core.startswith(".*") and core.endswith(".*") and _META.search(re.sub(r"\\.", "", core[2:-2])) is None:
        return Pred(field, "contains", re.sub(r"\\(.)", r"\1", core[2:-2]))
    return Pred(field, "regex", pattern)


def _ref(path: str, lookups: dict[str, str]) -> FieldRef:
    head, _, rest = path.partition(".")
    if head in lookups and rest:
        return FieldRef(lookups[head], rest)
    return FieldRef(None, path)


def _field_cond(path: str, spec: Any, lookups: dict[str, str]) -> Cond:
    f = _ref(path, lookups)
    if isinstance(spec, re.Pattern):
        return regex_to_pred(f, spec.pattern)
    if not isinstance(spec, dict) or not spec or not all(k.startswith("$") for k in spec):
        if isinstance(spec, dict):
            raise UnsupportedQuery("mql: whole-subdocument equality")
        return Pred(f, "null") if spec is None else Pred(f, "eq", spec)
    preds: list[Cond] = []
    for op, v in spec.items():
        if op in _CMP:
            if op in ("$eq", "$ne") and v is None:
                preds.append(Pred(f, "null" if op == "$eq" else "notnull"))
            elif isinstance(v, re.Pattern):
                raise UnsupportedQuery("mql: regex inside comparison")
            else:
                preds.append(Pred(f, _CMP[op], list(v) if op in ("$in", "$nin") else v))
        elif op == "$exists":
            preds.append(Pred(f, "notnull" if v else "null"))
        elif op == "$regex":
            pat = v.pattern if isinstance(v, re.Pattern) else str(v)
            preds.append(regex_to_pred(f, pat))
        elif op == "$options":
            continue
        elif op == "$not":
            preds.append(negate(_field_cond(path, v, lookups)))
        elif op == "$elemMatch":
            if all(k.startswith("$") for k in v):        # array of scalars
                preds.append(_field_cond(path, v, lookups))
            else:
                preds.append(_filter(v, lookups, prefix=path + "."))  # type: ignore[arg-type]
        elif op == "$all":
            preds.extend(Pred(f, "eq", x) for x in v)
        else:
            raise UnsupportedQuery(f"mql: operator {op}")
    c = conj(*preds)
    assert c is not None
    return c


def _filter(flt: dict, lookups: dict[str, str], prefix: str = "") -> Cond | None:
    parts: list[Cond | None] = []
    for k, v in flt.items():
        if k in ("$and", "$or", "$nor"):
            subs = [c for c in (_filter(x, lookups, prefix) for x in v) if c is not None]
            if k == "$and":
                parts.append(conj(*subs))
            elif k == "$or":
                parts.append(subs[0] if len(subs) == 1 else BoolOp("OR", subs))
            else:
                parts.append(BoolOp("NOT", [subs[0] if len(subs) == 1 else BoolOp("OR", subs)]))
        elif k.startswith("$"):
            raise UnsupportedQuery(f"mql: top-level {k}")
        else:
            parts.append(_field_cond(prefix + k, v, lookups))
    return conj(*parts)


def _projection(proj: dict | None, lookups: dict[str, str]) -> list[Expr]:
    if not proj:
        return []
    inc = [k for k, v in proj.items() if k != "_id" and (v is True or v == 1)]
    if any(not isinstance(v, (int, bool)) for v in proj.values()):
        raise UnsupportedQuery("mql: computed projection")
    if not inc and proj.get("_id") in (1, True):
        return [FieldRef(None, "_id")]
    return [_ref(k, lookups) for k in inc]




_FCMP = {"$eq": "eq", "$ne": "ne", "$gt": "gt", "$gte": "gte", "$lt": "lt", "$lte": "lte"}


def _array_filter(spec: dict, lookups: dict[str, str]) -> tuple[FieldRef, Cond]:
    inp, var, cond = spec.get("input"), "$$" + spec.get("as", "this"), spec.get("cond")
    if not (isinstance(inp, str) and inp.startswith("$") and isinstance(cond, dict) and len(cond) == 1):
        raise UnsupportedQuery("mql: computed $filter")
    ref = _ref(inp[1:], lookups)
    (op, arg), = cond.items()
    if op == "$regexMatch" and isinstance(arg, dict) and arg.get("input") == var \
            and isinstance(arg.get("regex"), (str, re.Pattern)):
        rx = arg["regex"]
        return ref, regex_to_pred(ref, rx.pattern if isinstance(rx, re.Pattern) else rx)
    if op in _FCMP and isinstance(arg, list) and len(arg) == 2 and arg[0] == var \
            and not isinstance(arg[1], (dict, list)):
        return ref, Pred(ref, _FCMP[op], arg[1])
    raise UnsupportedQuery("mql: computed $filter")


def _sort(sort: dict, alias: dict[str, Expr], lookups: dict[str, str]) -> list[OrderItem]:
    out = []
    for k, d in sort.items():
        e = alias.get(k) or _ref(k, lookups)
        out.append(OrderItem(e, d in (-1, "desc", "descending")))
    return out


def mql_to_ir(q: MQLQuery, schema: Schema | None = None) -> Plan:
    plan = Plan([q.collection])
    if q.op in ("find", "count", "distinct"):
        plan.where = _filter(q.filter, {})
        if q.op == "count" or q.count_after:
            plan.select = [Agg("COUNT")]
            return plan
        if q.op == "distinct":
            plan.select, plan.distinct = [FieldRef(None, q.key or "")], True
            return plan
        plan.select = _projection(q.projection, {})
        if q.sort:
            plan.order_by = _sort(q.sort, {}, {})
        plan.limit = q.limit if q.limit else None
        plan.offset = q.skip or None
        return plan
    return _pipeline(q, plan)


def _acc(spec: Any, lookups: dict[str, str]) -> Agg:
    if not isinstance(spec, dict) or len(spec) != 1:
        raise UnsupportedQuery("mql: accumulator")
    (op, arg), = spec.items()
    if op == "$sum" and isinstance(arg, (int, float)) and arg == 1:
        return Agg("COUNT")
    if op == "$count" and arg == {}:
        return Agg("COUNT")
    if op in _ACC and isinstance(arg, str) and arg.startswith("$"):
        return Agg(_ACC[op], _ref(arg[1:], lookups))
    if op == "$addToSet" and isinstance(arg, str) and arg.startswith("$"):
        return Agg("COUNT", _ref(arg[1:], lookups), distinct=True)  # completed by $size
    raise UnsupportedQuery(f"mql: accumulator {op}")


def _pipeline(q: MQLQuery, plan: Plan) -> Plan:
    lookups: dict[str, str] = {}
    alias: dict[str, Expr] = {}
    grouped = False
    sets: dict[str, Agg] = {}          # $addToSet aliases waiting for $size
    project_done = False
    for st in q.pipeline:
        if not isinstance(st, dict) or len(st) != 1:
            raise UnsupportedQuery("mql: malformed stage")
        (name, body), = st.items()
        if name == "$match":
            if grouped:
                plan.having = conj(plan.having, _having(body, alias))
            else:
                plan.where = conj(plan.where, _filter(body, lookups))
        elif name == "$unwind":
            continue  # access structure
        elif name == "$lookup":
            if not {"from", "localField", "foreignField", "as"} <= set(body):
                raise UnsupportedQuery("mql: pipeline $lookup")
            lookups[body["as"]] = body["from"]
            if body["from"] not in plan.entities:
                plan.entities.append(body["from"])
        elif name == "$group":
            if grouped:
                raise UnsupportedQuery("mql: multiple $group stages")
            grouped = True
            gid = body.get("_id")
            if isinstance(gid, str) and gid.startswith("$"):
                r = _ref(gid[1:], lookups)
                plan.group_by = [r]
                alias["_id"] = r
            elif isinstance(gid, dict):
                for k, v in gid.items():
                    if not (isinstance(v, str) and v.startswith("$")):
                        raise UnsupportedQuery("mql: computed group key")
                    r = _ref(v[1:], lookups)
                    plan.group_by.append(r)
                    alias[f"_id.{k}"] = r
            elif isinstance(gid, (list, dict)):
                raise UnsupportedQuery("mql: computed group key")
            # any other constant key (null, "null", 1, ...) = one global group
            plan.select = list(plan.group_by)
            for k, v in body.items():
                if k == "_id":
                    continue
                a = _acc(v, lookups)
                alias[k] = a
                if a.distinct:
                    sets[k] = a
                else:
                    plan.select.append(a)
        elif name == "$sortByCount":
            r = _ref(body[1:], lookups)
            plan.group_by, plan.select = [r], [r, Agg("COUNT")]
            plan.order_by = [OrderItem(Agg("COUNT"), True)]
            alias.update({"_id": r, "count": Agg("COUNT")})
            grouped = True
        elif name == "$count":
            if grouped:
                if len(plan.group_by) != 1 or plan.having is not None:
                    raise UnsupportedQuery("mql: $count over groups")
                plan.select = [Agg("COUNT", plan.group_by[0], True)]
                plan.group_by = []
                grouped = False
            else:
                plan.select = [Agg("COUNT")]
        elif name == "$sort":
            plan.order_by = _sort(body, alias, lookups)
        elif name == "$limit":
            plan.limit = int(body)
        elif name == "$skip":
            plan.offset = int(body)
        elif name == "$project":
            sel: list[Expr] = []
            for k, v in body.items():
                if v in (0, False):
                    continue
                if isinstance(v, dict) and "$size" in v and isinstance(v["$size"], str) \
                        and v["$size"][1:] in sets:
                    a = sets[v["$size"][1:]]
                    alias[k] = a
                    sel.append(a)
                elif v in (1, True):
                    sel.append(alias.get(k) or _ref(k, lookups))
                elif isinstance(v, str) and v.startswith("$") and v[1:] in alias:
                    alias[k] = alias[v[1:]]
                    sel.append(alias[v[1:]])
                elif isinstance(v, str) and v.startswith("$") and not grouped:
                    alias[k] = _ref(v[1:], lookups)
                    sel.append(alias[k])
                elif isinstance(v, dict) and set(v) == {"$filter"} and not grouped:
                    # element filter on an array field: intent = select the array
                    # elements that satisfy the condition (element-level WHERE)
                    ref, cond = _array_filter(v["$filter"], lookups)
                    plan.where = conj(plan.where, cond)
                    alias[k] = ref
                    sel.append(ref)
                else:
                    raise UnsupportedQuery("mql: computed $project")
            if sel:
                plan.select = sel
            project_done = True
        elif name in ("$addFields", "$set") and grouped and all(
                isinstance(v, dict) and set(v) == {"$size"} and v["$size"][1:] in sets for v in body.values()):
            for k, v in body.items():
                alias[k] = sets[v["$size"][1:]]
                plan.select.append(alias[k])
        else:
            raise UnsupportedQuery(f"mql: stage {name}")
    if sets and not any(a in plan.select for a in sets.values()) and not project_done:
        raise UnsupportedQuery("mql: $addToSet without $size")
    return plan


def _having(body: dict, alias: dict[str, Expr]) -> Cond | None:
    parts: list[Cond | None] = []
    for k, v in body.items():
        if k in ("$and", "$or"):
            subs = [c for c in (_having(x, alias) for x in v) if c is not None]
            parts.append(conj(*subs) if k == "$and" else BoolOp("OR", subs))
            continue
        e = alias.get(k)
        if e is None:
            raise UnsupportedQuery(f"mql: $match after $group on unknown field {k}")
        c = _field_cond("__x__", v, {})
        for p in iter_preds(c):
            p.left = e
        parts.append(c)
    return conj(*parts)


# ================================================================= render
def _esc(s: Any) -> str:
    return re.escape(str(s))


def _is_array(schema: Schema | None, ent: str, path: str) -> bool:
    f = schema.field(ent, path) if schema else None
    return bool(f and f.array)


def array_prefix(schema: Schema | None, ent: str, path: str) -> str | None:
    """Longest prefix of ``path`` that is an array of objects (for $unwind /
    $elemMatch).  For an array of scalars returns ``path`` itself."""
    if not _is_array(schema, ent, path):
        return None
    segs = path.split(".")
    if schema is None:
        return None
    e = schema.entity(ent)
    if e is None:
        return None
    # if another field shares the first k segments and is an array, the array is at that prefix
    for k in range(1, len(segs)):
        pre = ".".join(segs[:k])
        sibs = [f for p, f in e.fields.items() if p.startswith(pre + ".")]
        if sibs and all(f.array for f in sibs) and len(sibs) > 1:
            return pre
    if len(segs) > 1:
        return ".".join(segs[:-1])
    return path


def _pred_mql(p: Pred) -> tuple[str, Any]:
    assert isinstance(p.left, FieldRef)
    path, op, v = p.left.path, p.op, p.value
    if op == "eq":
        return path, v
    if op in ("ne", "gt", "gte", "lt", "lte", "in", "nin"):
        return path, {f"${op}": v}
    if op == "contains":
        return path, {"$regex": _esc(v), "$options": "i"}
    if op == "startswith":
        return path, {"$regex": "^" + _esc(v), "$options": "i"}
    if op == "endswith":
        return path, {"$regex": _esc(v) + "$", "$options": "i"}
    if op == "regex":
        return path, {"$regex": str(v)}
    if op == "null":
        return path, None
    if op == "notnull":
        return path, {"$ne": None}
    raise UnsupportedQuery(op)


def _merge(parts: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    extra = []
    for k, v in parts:
        if k in out:
            if isinstance(out[k], dict) and isinstance(v, dict) and not set(out[k]) & set(v):
                out[k] = {**out[k], **v}
            else:
                extra.append({k: v})
        else:
            out[k] = v
    if extra:
        return {"$and": [out] + extra}
    return out


def render_filter(c: Cond | None, schema: Schema | None, ent: str) -> dict:
    if c is None:
        return {}
    if isinstance(c, Pred):
        if not isinstance(c.left, FieldRef):
            raise UnsupportedQuery("mql: aggregate in WHERE")
        return _merge([_pred_mql(c)])
    if c.op == "NOT":
        inner = c.args[0]
        if isinstance(inner, Pred) and inner.op in ("contains", "startswith", "endswith", "regex"):
            k, v = _pred_mql(inner)
            return {k: {"$not": re.compile(v["$regex"], re.I if v.get("$options") else 0)}}
        return {"$nor": [render_filter(inner, schema, ent)]}
    if c.op == "OR":
        return {"$or": [render_filter(a, schema, ent) for a in c.args]}
    # AND: group predicates on the same array-of-objects prefix into $elemMatch
    simple: list[tuple[str, Any]] = []
    elem: dict[str, list[Pred]] = {}
    complex_: list[dict] = []
    for a in c.args:
        if isinstance(a, Pred) and isinstance(a.left, FieldRef):
            pre = array_prefix(schema, ent, a.left.path)
            if pre and pre != a.left.path:
                elem.setdefault(pre, []).append(a)
                continue
            simple.append(_pred_mql(a))
        else:
            complex_.append(render_filter(a, schema, ent))
    for pre, ps in elem.items():
        if len(ps) == 1:
            simple.append(_pred_mql(ps[0]))
        else:
            inner = _merge([(k[len(pre) + 1:], v) for k, v in map(_pred_mql, ps)])
            simple.append((pre, {"$elemMatch": inner}))
    out = _merge(simple)
    if complex_:
        if "$and" in out:
            out["$and"].extend(complex_)
        elif out:
            out = {"$and": [out] + complex_}
        else:
            out = complex_[0] if len(complex_) == 1 else {"$and": complex_}
    return out


def _alias(e: Expr) -> str:
    if isinstance(e, FieldRef):
        return e.path.replace(".", "_")
    if e.field is None:
        return "count"
    return f"{e.func.lower()}{'_distinct' if e.distinct else ''}_{e.field.path.replace('.', '_')}"


def render_mql(plan: Plan, schema: Schema | None) -> str:
    if len(plan.entities) > 1:
        raise UnsupportedQuery("mql render: multi-collection plans need $lookup wiring")
    ent = plan.source
    q = MQLQuery(ent, "find")
    aggs = plan.aggregates()
    q.filter = render_filter(plan.where, schema, ent)
    if not aggs and not plan.group_by and plan.having is None:
        if plan.distinct and len(plan.select) == 1 and not plan.order_by and plan.limit is None:
            q.op, q.key = "distinct", plan.select[0].path  # type: ignore[union-attr]
            return q.to_shell()
        if not plan.distinct:
            if plan.select:
                q.projection = {e.path: 1 for e in plan.select}  # type: ignore[union-attr]
                if not any(e.path == "_id" for e in plan.select):  # type: ignore[union-attr]
                    q.projection["_id"] = 0
            if plan.order_by:
                q.sort = {o.expr.path: -1 if o.desc else 1 for o in plan.order_by}  # type: ignore[union-attr]
            q.limit, q.skip = plan.limit, plan.offset
            return q.to_shell()
        # DISTINCT a, b with order/limit -> grouping
        plan = plan.copy(group_by=[e for e in plan.select if isinstance(e, FieldRef)], distinct=False)
    if plan.select == [Agg("COUNT")] and not plan.group_by and plan.having is None and \
            not plan.order_by and plan.limit is None:
        q.op = "count"
        return q.to_shell()
    q.op = "aggregate"
    pipe: list[dict] = []
    if q.filter:
        pipe.append({"$match": q.filter})
    # $unwind arrays touched by grouping / aggregated fields
    unwind: list[str] = []
    for r in list(plan.group_by) + [a.field for a in aggs if a.field is not None]:
        pre = array_prefix(schema, ent, r.path)
        if pre and pre not in unwind:
            unwind.append(pre)
    for pre in sorted(unwind, key=lambda s: s.count(".")):
        pipe.append({"$unwind": "$" + pre})
    if unwind and plan.where is not None:
        # element-level predicates are re-applied after unwinding (flattened-row semantics)
        w = plan.where
        top = [w] if isinstance(w, Pred) else (w.args if isinstance(w, BoolOp) and w.op == "AND" else [])
        elem_preds = [p for p in top if isinstance(p, Pred) and isinstance(p.left, FieldRef)
                      and any(p.left.path == u or p.left.path.startswith(u + ".") for u in unwind)]
        if elem_preds:
            pipe.append({"$match": _merge([_pred_mql(p) for p in elem_preds])})
    group: dict[str, Any] = {}
    keymap: dict[str, str] = {}
    if len(plan.group_by) == 1:
        group["_id"] = "$" + plan.group_by[0].path
        keymap[repr(plan.group_by[0])] = "_id"
    elif plan.group_by:
        group["_id"] = {_alias(g): "$" + g.path for g in plan.group_by}
        for g in plan.group_by:
            keymap[repr(g)] = f"_id.{_alias(g)}"
    else:
        group["_id"] = None
    sizes: dict[str, str] = {}
    for a in aggs:
        name = _alias(a)
        if a.field is None:
            group[name] = {"$sum": 1}
        elif a.func == "COUNT" and a.distinct:
            group[name + "__set"] = {"$addToSet": "$" + a.field.path}
            sizes[name] = name + "__set"
        elif a.func == "COUNT":
            group[name] = {"$sum": {"$cond": [{"$gt": ["$" + a.field.path, None]}, 1, 0]}}
        else:
            group[name] = {f"${a.func.lower()}": "$" + a.field.path}
        keymap[repr(a)] = name
    pipe.append({"$group": group})
    if sizes:
        pipe.append({"$addFields": {n: {"$size": "$" + s} for n, s in sizes.items()}})
    if plan.having is not None:
        hav = plan.having

        def sub(c: Cond) -> Cond:
            if isinstance(c, Pred):
                key = keymap.get(repr(c.left))
                if key is None:
                    raise UnsupportedQuery("mql: HAVING on non-selected expression")
                return Pred(FieldRef(None, key), c.op, c.value)
            return BoolOp(c.op, [sub(a) for a in c.args])
        pipe.append({"$match": render_filter(sub(hav), None, ent)})
    if plan.order_by:
        srt = {}
        for o in plan.order_by:
            key = keymap.get(repr(o.expr))
            if key is None:
                raise UnsupportedQuery("mql: ORDER BY on non-grouped field")
            srt[key] = -1 if o.desc else 1
        pipe.append({"$sort": srt})
    if plan.offset:
        pipe.append({"$skip": plan.offset})
    if plan.limit is not None:
        pipe.append({"$limit": plan.limit})
    proj: dict[str, Any] = {"_id": 0}
    for e in plan.select or plan.group_by:
        key = keymap.get(repr(e))
        if key is None:
            raise UnsupportedQuery("mql: selected field is not grouped")
        proj[_alias(e)] = "$" + key if key.startswith("_id") else 1
    pipe.append({"$project": proj})
    q.pipeline = pipe
    return q.to_shell()
