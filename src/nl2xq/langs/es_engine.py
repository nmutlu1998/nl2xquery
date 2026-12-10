"""In-memory Elasticsearch emulator (subset of the Query DSL).

Purpose: validate the ES translation of M2Q2 offline and run unit tests without a
cluster.  It deliberately reproduces ES behaviours that commonly break naive
MQL->ES translations:

* dynamic mapping: strings are ``text`` (lower-cased tokens) with a ``.keyword``
  sub-field, so ``term`` on a text field is case/token sensitive;
* arrays of objects are flattened unless the path is mapped ``nested``;
* ``size`` defaults to 10 for hits and for ``terms`` aggregations;
* ``terms`` aggregation on a ``text`` field is an error.

Mappings come from :class:`nl2xq.data.schema.Schema` (``text``/``keyword``/
``es_nested`` field flags); fields absent from the schema use dynamic mapping.
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import math
import re
from dataclasses import dataclass
from typing import Any

from nl2xq.data.schema import Schema
from nl2xq.langs.base import Executor, QueryError
from nl2xq.langs.es import ESQuery, parse_es

_TOKEN = re.compile(r"\w+", re.U)


def analyze(s: Any) -> list[str]:
    return _TOKEN.findall(str(s).lower())


@dataclass
class Ctx:
    doc: dict
    scope: str | None = None        # nested path, e.g. "cast"
    elem: dict | None = None        # current nested element


def _walk(obj: Any, parts: list[str]) -> list[Any]:
    if not parts:
        if isinstance(obj, list):
            out = []
            for x in obj:
                out.extend(_walk(x, []))
            return out
        return [obj]
    if isinstance(obj, list):
        out = []
        for x in obj:
            out.extend(_walk(x, parts))
        return out
    if isinstance(obj, dict):
        if parts[0] in obj:
            return _walk(obj[parts[0]], parts[1:])
        # dotted key stored literally
        for k in range(len(parts), 1, -1):
            key = ".".join(parts[:k])
            if key in obj:
                return _walk(obj[key], parts[k:])
    return []


class Mapping:
    def __init__(self, schema: Schema | None, index: str | None):
        self.schema, self.index = schema, index

    def field(self, path: str):
        if self.schema is None:
            return None
        return self.schema.field(self.index, path)

    def kind(self, path: str) -> str:
        """'keyword', 'text', 'number', 'date', 'bool' for an indexed path."""
        if path.endswith(".keyword"):
            base = self.field(path[:-8])
            if base is not None and base.keyword and not base.text:
                return "missing"
            return "keyword"
        f = self.field(path)
        if f is None:
            return "dynamic"
        if f.keyword:
            return "keyword"
        if f.text or f.dtype == "string":
            return "text"
        return f.dtype

    def nested_paths(self) -> set[str]:
        if self.schema is None:
            return set()
        e = self.schema.entity(self.index or "")
        return {f.es_nested for f in (e.fields.values() if e else []) if f.es_nested}


class InMemoryES:
    def __init__(self, data: dict[str, dict[str, list[dict]]], schemas: dict[str, Schema] | None = None):
        """``data[db_id][index] = docs``."""
        self.data = data
        self.schemas = schemas or {}

    # ----------------------------------------------------------- values
    def values(self, ctx: Ctx, path: str, m: Mapping) -> list[Any]:
        base = path[:-8] if path.endswith(".keyword") else path
        if ctx.scope and base.startswith(ctx.scope + "."):
            vals = _walk(ctx.elem, base[len(ctx.scope) + 1:].split("."))
        else:
            vals = _walk(ctx.doc, base.split("."))
        return [v for v in vals if v is not None]

    def _cmp_vals(self, ctx: Ctx, path: str, m: Mapping) -> list[Any]:
        """Indexed terms for exact-match semantics."""
        kind = m.kind(path)
        vals = self.values(ctx, path, m)
        if kind == "missing":
            return []
        if kind in ("text", "dynamic") and not path.endswith(".keyword"):
            out: list[Any] = []
            for v in vals:
                if isinstance(v, str):
                    out.extend(analyze(v))
                else:
                    out.append(v)
            return out
        return vals

    # ---------------------------------------------------------- queries
    def match(self, q: dict, ctx: Ctx, m: Mapping) -> float:
        """Returns a score > 0 when the doc matches, 0 otherwise."""
        if not q:
            return 1.0
        if len(q) != 1:
            raise QueryError(f"es: query clause must have one key: {list(q)}")
        (kind, body), = q.items()
        if kind == "match_all":
            return 1.0
        if kind == "match_none":
            return 0.0
        if kind == "bool":
            return self._bool(body, ctx, m)
        if kind == "constant_score":
            return 1.0 if self.match(body.get("filter", {}), ctx, m) else 0.0
        if kind == "nested":
            path = body["path"]
            elems = _walk(ctx.doc, path.split("."))
            elems = [e for e in elems if isinstance(e, dict)]
            scores = [self.match(body.get("query", {}), Ctx(ctx.doc, path, e), m) for e in elems]
            return max(scores, default=0.0)
        if kind == "exists":
            return 1.0 if self.values(ctx, body["field"], m) else 0.0
        if kind == "ids":
            return 1.0 if str(ctx.doc.get("_id")) in {str(x) for x in body.get("values", [])} else 0.0
        if kind in ("term", "terms", "range", "prefix", "wildcard", "regexp", "match",
                    "match_phrase", "match_phrase_prefix", "fuzzy"):
            if kind == "terms":
                (field, wanted), = [(k, v) for k, v in body.items() if k != "boost"]
                vals = self._cmp_vals(ctx, field, m)
                return 1.0 if any(_eq(v, w) for v in vals for w in wanted) else 0.0
            (field, spec), = body.items()
            return self._leaf(kind, field, spec, ctx, m)
        if kind == "multi_match":
            fields = [f.split("^")[0] for f in body.get("fields", [])]
            return max((self._leaf("match", f, {"query": body["query"], "operator": body.get("operator", "or")},
                                   ctx, m) for f in fields), default=0.0)
        raise QueryError(f"es: unsupported query type {kind}")

    def _bool(self, b: dict, ctx: Ctx, m: Mapping) -> float:
        def lst(x):
            return x if isinstance(x, list) else [x] if x else []
        score = 0.0
        for c in lst(b.get("must")):
            s = self.match(c, ctx, m)
            if not s:
                return 0.0
            score += s
        for c in lst(b.get("filter")):
            if not self.match(c, ctx, m):
                return 0.0
        for c in lst(b.get("must_not")):
            if self.match(c, ctx, m):
                return 0.0
        should = lst(b.get("should"))
        if should:
            hits = [self.match(c, ctx, m) for c in should]
            n_hit = sum(1 for h in hits if h)
            msm = b.get("minimum_should_match")
            if msm is None:
                msm = 0 if (b.get("must") or b.get("filter")) else 1
            if isinstance(msm, str):
                msm = math.floor(len(should) * float(msm.rstrip("%")) / 100) if msm.endswith("%") else int(msm)
            if n_hit < msm:
                return 0.0
            score += sum(hits)
        return score or 1.0

    def _leaf(self, kind: str, field: str, spec: Any, ctx: Ctx, m: Mapping) -> float:
        if kind == "range":
            vals = [v for v in self.values(ctx, field, m)]
            for v in vals:
                ok = True
                for op, bound in spec.items():
                    if op not in ("gt", "gte", "lt", "lte"):
                        continue
                    a, b = _comparable(v, bound)
                    if a is None:
                        ok = False
                        break
                    ok &= {"gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b}[op]
                if ok:
                    return 1.0
            return 0.0
        if isinstance(spec, dict):
            val = spec.get("value", spec.get("query"))
            opts = spec
        else:
            val, opts = spec, {}
        if kind in ("term", "fuzzy"):
            vals = self._cmp_vals(ctx, field, m)
            ci = opts.get("case_insensitive", False)
            return 1.0 if any(_eq(v, val, ci) for v in vals) else 0.0
        if kind in ("prefix", "wildcard", "regexp"):
            vals = [str(v) for v in self._cmp_vals(ctx, field, m)]
            ci = opts.get("case_insensitive", False)
            pat = str(val)
            if kind == "prefix":
                rx = re.compile(re.escape(pat) + ".*", re.S | (re.I if ci else 0))
            elif kind == "wildcard":
                rx = re.compile(fnmatch.translate(pat), re.I if ci else 0)
            else:
                rx = re.compile(pat, re.S | (re.I if ci else 0))
            return 1.0 if any(rx.fullmatch(v) for v in vals) else 0.0
        # full-text
        kindf = m.kind(field)
        raw = self.values(ctx, field, m)
        if kindf in ("keyword",) or field.endswith(".keyword"):
            return 1.0 if any(_eq(v, val) for v in raw) else 0.0
        if kindf in ("number", "date", "bool"):
            return 1.0 if any(_eq(v, val) for v in raw) else 0.0
        qt = analyze(val)
        if not qt:
            return 0.0
        if kind == "match":
            toks = set()
            for v in raw:
                toks.update(analyze(v))
            hit = [t in toks for t in qt]
            if opts.get("operator", "or").lower() == "and":
                return float(len(qt)) if all(hit) else 0.0
            return float(sum(hit))
        # phrase
        for v in raw:
            dt = analyze(v)
            n = len(qt)
            for i in range(len(dt) - n + 1):
                window = dt[i:i + n]
                if window[:-1] == qt[:-1] and (window[-1] == qt[-1] or
                                               (kind == "match_phrase_prefix" and window[-1].startswith(qt[-1]))):
                    return float(n)
        return 0.0

    # ------------------------------------------------------------ search
    def search(self, db_id: str, index: str, body: dict) -> dict:
        docs = self.data.get(db_id, {}).get(index)
        if docs is None:
            raise QueryError(f"es: no such index {index}")
        m = Mapping(self.schemas.get(db_id), index)
        q = body.get("query", {"match_all": {}})
        scored = []
        for i, d in enumerate(docs):
            s = self.match(q, Ctx(d), m)
            if s:
                scored.append((s, i, d))
        total = len(scored)
        sort = body.get("sort")
        if sort:
            scored = self._sort(scored, sort, m)
        elif any(k in str(q) for k in ("'match'", "'match_phrase'", "'multi_match'")):
            scored.sort(key=lambda t: (-t[0], t[1]))
        frm, size = int(body.get("from", 0)), int(body.get("size", 10))
        if frm + size > 10000:
            raise QueryError("es: result window is too large (from + size > 10000)")
        page = scored[frm: frm + size]
        hits = [{"_index": index, "_score": s, "_source": _source_filter(d, body.get("_source"))}
                for s, _, d in page]
        resp: dict[str, Any] = {"hits": {"total": {"value": total, "relation": "eq"}, "hits": hits}}
        aggs = body.get("aggs") or body.get("aggregations")
        if aggs:
            resp["aggregations"] = self._aggs(aggs, [Ctx(d) for _, _, d in scored], m)
        return resp

    def count(self, db_id: str, index: str, body: dict | None) -> dict:
        r = self.search(db_id, index, {"query": (body or {}).get("query", {"match_all": {}}), "size": 0})
        return {"count": r["hits"]["total"]["value"]}

    def _sort(self, scored: list, sort: Any, m: Mapping) -> list:
        items = sort if isinstance(sort, list) else [sort]
        keys = []
        for it in items:
            if isinstance(it, str):
                keys.append((it, "desc" if it == "_score" else "asc"))
            else:
                (f, spec), = it.items()
                keys.append((f, spec if isinstance(spec, str) else spec.get("order", "asc")))
        out = list(scored)
        for f, order in reversed(keys):
            desc = order == "desc"
            if f == "_score":
                out.sort(key=lambda t: t[0], reverse=desc)
                continue
            if m.kind(f) == "text" and not f.endswith(".keyword"):
                raise QueryError(f"es: cannot sort on text field {f} (fielddata disabled)")

            def key(t, f=f, desc=desc):
                vals = self.values(Ctx(t[2]), f, m)
                if not vals:
                    return (1, 0)
                v = max(vals, key=_sort_key) if desc else min(vals, key=_sort_key)
                return (0, _sort_key(v))
            present = [t for t in out if self.values(Ctx(t[2]), f, m)]
            missing = [t for t in out if not self.values(Ctx(t[2]), f, m)]
            present.sort(key=key, reverse=desc)
            out = present + missing
        return out

    # -------------------------------------------------------- aggregations
    def _aggs(self, aggs: dict, ctxs: list[Ctx], m: Mapping) -> dict:
        out = {}
        for name, spec in aggs.items():
            sub = spec.get("aggs") or spec.get("aggregations")
            types = [k for k in spec if k not in ("aggs", "aggregations", "meta")]
            if len(types) != 1:
                raise QueryError(f"es: aggregation {name} must have exactly one type")
            t = types[0]
            body = spec[t]
            if t == "terms":
                out[name] = self._terms(body, ctxs, m, sub)
            elif t in ("avg", "sum", "min", "max", "value_count", "cardinality", "stats"):
                out[name] = _metric(t, [v for c in ctxs for v in self.values(c, body["field"], m)])
                if t == "value_count":
                    out[name] = {"value": len([v for c in ctxs for v in self.values(c, body["field"], m)])}
                if t == "cardinality":
                    out[name] = {"value": len({_hashable(v) for c in ctxs for v in self._cmp_vals(c, body["field"], m)})}
            elif t == "nested":
                path = body["path"]
                inner = [Ctx(c.doc, path, e) for c in ctxs
                         for e in _walk(c.doc, path.split(".")) if isinstance(e, dict)]
                r = {"doc_count": len(inner)}
                if sub:
                    r.update(self._aggs(sub, inner, m))
                out[name] = r
            elif t == "reverse_nested":
                seen, inner = set(), []
                for c in ctxs:
                    if id(c.doc) not in seen:
                        seen.add(id(c.doc))
                        inner.append(Ctx(c.doc))
                r = {"doc_count": len(inner)}
                if sub:
                    r.update(self._aggs(sub, inner, m))
                out[name] = r
            elif t == "filter":
                inner = [c for c in ctxs if self.match(body, c, m)]
                r = {"doc_count": len(inner)}
                if sub:
                    r.update(self._aggs(sub, inner, m))
                out[name] = r
            elif t == "top_hits":
                size = body.get("size", 3)
                out[name] = {"hits": {"hits": [{"_source": _source_filter(c.doc, body.get("_source"))}
                                               for c in ctxs[:size]]}}
            elif t in ("bucket_selector", "bucket_sort"):
                continue  # applied by the parent terms aggregation
            else:
                raise QueryError(f"es: unsupported aggregation {t}")
        return out

    def _terms(self, body: dict, ctxs: list[Ctx], m: Mapping, sub: dict | None) -> dict:
        f = body["field"]
        if m.kind(f) == "text" and not f.endswith(".keyword"):
            raise QueryError(f"es: terms aggregation on text field {f} (fielddata disabled)")
        if m.kind(f) == "dynamic" and not f.endswith(".keyword"):
            sample = next((v for c in ctxs for v in self.values(c, f, m)), None)
            if isinstance(sample, str):
                raise QueryError(f"es: terms aggregation on text field {f} (use {f}.keyword)")
        groups: dict[Any, list[Ctx]] = {}
        for c in ctxs:
            seen = set()
            for v in self.values(c, f, m):
                h = _hashable(v)
                if h in seen:
                    continue
                seen.add(h)
                groups.setdefault(h, []).append(c)
        buckets = []
        for k, cs in groups.items():
            b = {"key": k, "doc_count": len(cs)}
            if sub:
                b.update(self._aggs(sub, cs, m))
            buckets.append(b)
        if body.get("min_doc_count", 1) > 1:
            buckets = [b for b in buckets if b["doc_count"] >= body["min_doc_count"]]
        # pipeline aggs (HAVING)
        for _n, spec in (sub or {}).items():
            if "bucket_selector" in spec:
                bs = spec["bucket_selector"]
                buckets = [b for b in buckets if _eval_script(bs["script"], {
                    var: _bucket_path(b, p) for var, p in bs["buckets_path"].items()})]
        order = body.get("order", [{"_count": "desc"}, {"_key": "asc"}])
        order = order if isinstance(order, list) else [order]
        if order and "_key" not in [list(o)[0] for o in order]:
            order = order + [{"_key": "asc"}]
        for o in reversed(order):
            (k, d), = o.items()
            buckets.sort(key=lambda b, k=k: _sort_key(b["key"] if k == "_key" else
                                                      b["doc_count"] if k == "_count" else _bucket_path(b, k)),
                         reverse=d == "desc")
        for _n, spec in (sub or {}).items():
            if "bucket_sort" in spec:
                bs = spec["bucket_sort"]
                for s in reversed(bs.get("sort", [])):
                    (k, d), = s.items() if isinstance(s, dict) else [(s, "asc")]
                    d = d if isinstance(d, str) else d.get("order", "asc")
                    buckets.sort(key=lambda b, k=k: _sort_key(_bucket_path(b, k)), reverse=d == "desc")
                buckets = buckets[bs.get("from", 0): bs.get("from", 0) + bs.get("size", len(buckets))]
        return {"buckets": buckets[: body.get("size", 10)]}


# ---------------------------------------------------------------- helpers
def _hashable(v: Any) -> Any:
    if isinstance(v, (list, dict)):
        return repr(v)
    return v


def _eq(v: Any, w: Any, ci: bool = False) -> bool:
    if isinstance(v, bool) or isinstance(w, bool):
        return str(v).lower() == str(w).lower()
    if isinstance(v, (int, float)) and isinstance(w, (int, float)):
        return float(v) == float(w)
    if isinstance(v, (int, float)) and isinstance(w, str):
        try:
            return float(v) == float(w)
        except ValueError:
            return False
    if isinstance(v, _dt.datetime):
        v = v.isoformat()
    sv, sw = str(v), str(w)
    return sv.lower() == sw.lower() if ci else sv == sw


def _comparable(v: Any, b: Any) -> tuple[Any, Any]:
    if isinstance(v, bool):
        return None, None
    if isinstance(v, (int, float)):
        try:
            return float(v), float(b)
        except (TypeError, ValueError):
            return None, None
    if isinstance(v, _dt.datetime):
        v = v.isoformat()
    if isinstance(b, _dt.datetime):
        b = b.isoformat()
    return str(v), str(b)


def _sort_key(v: Any) -> Any:
    if isinstance(v, bool):
        return (0, int(v), "")
    if isinstance(v, (int, float)):
        return (0, float(v), "")
    if v is None:
        return (2, 0, "")
    return (1, 0, str(v.isoformat() if isinstance(v, _dt.datetime) else v))


def _metric(t: str, vals: list[Any]) -> dict:
    nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if t == "stats":
        return {"count": len(nums), "min": min(nums, default=None), "max": max(nums, default=None),
                "avg": sum(nums) / len(nums) if nums else None, "sum": sum(nums)}
    if t == "avg":
        return {"value": sum(nums) / len(nums) if nums else None}
    if t == "sum":
        return {"value": sum(nums)}
    if t == "min":
        return {"value": min(nums, default=None)}
    if t == "max":
        return {"value": max(nums, default=None)}
    return {"value": len(vals)}


def _bucket_path(b: dict, path: str) -> Any:
    if path == "_count":
        return b["doc_count"]
    if path == "_key":
        return b["key"]
    cur: Any = b
    for part in re.split(r"[>.]", path):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, dict):
        return cur.get("value", cur.get("doc_count"))
    return cur


_SCRIPT_CMP = re.compile(r"params\.(\w+)\s*(==|!=|>=|<=|>|<)\s*(-?[\d.]+)")


def _eval_script(script: Any, params: dict[str, Any]) -> bool:
    src = script if isinstance(script, str) else script.get("source", script.get("inline", ""))
    ors = [part for part in src.split("||")]
    for disj in ors:
        ok = True
        for conj in disj.split("&&"):
            m = _SCRIPT_CMP.search(conj)
            if not m:
                raise QueryError(f"es: unsupported bucket_selector script {src!r}")
            v = params.get(m[1])
            if v is None:
                ok = False
                break
            b = float(m[3])
            ok &= {"==": v == b, "!=": v != b, ">=": v >= b, "<=": v <= b, ">": v > b, "<": v < b}[m[2]]
        if ok:
            return True
    return False


def _source_filter(doc: dict, spec: Any) -> dict:
    d = {k: v for k, v in doc.items() if k != "_id"}
    if spec is None or spec is True:
        return d
    if spec is False:
        return {}
    includes = spec if isinstance(spec, list) else [spec] if isinstance(spec, str) else spec.get("includes", [])
    excludes = [] if isinstance(spec, (list, str)) else spec.get("excludes", [])
    out: dict = {}
    for inc in includes or []:
        _copy_path(d, out, inc.split("."))
    if not includes:
        out = dict(d)
    for exc in excludes:
        out.pop(exc, None)
    return out


def _copy_path(src: Any, dst: dict, parts: list[str]) -> None:
    if not isinstance(src, dict):
        return
    k = parts[0]
    if k == "*":
        dst.update(src)
        return
    if k not in src:
        return
    if len(parts) == 1:
        dst[k] = src[k]
        return
    v = src[k]
    if isinstance(v, list):
        lst = dst.setdefault(k, [{} for _ in v])
        for s, d in zip(v, lst):
            _copy_path(s, d, parts[1:])
    elif isinstance(v, dict):
        _copy_path(v, dst.setdefault(k, {}), parts[1:])


# --------------------------------------------------- response -> rows
def response_to_rows(q: ESQuery, resp: dict) -> list[dict[str, Any]]:
    """Turn an ES response into a table comparable with MQL/Cypher results.

    * ``_count`` endpoint or ``size: 0`` without aggs -> ``[{"count": n}]``
    * aggregations -> one row per leaf bucket (bucket keys + metrics + doc_count)
    * otherwise -> ``_source`` of each hit
    """
    if q.endpoint == "_count" or "count" in resp and "hits" not in resp:
        return [{"count": resp["count"]}]
    aggs = resp.get("aggregations")
    if aggs:
        return _agg_rows(aggs, {})
    if q.body.get("size") == 0:
        t = resp["hits"]["total"]
        return [{"count": t["value"] if isinstance(t, dict) else t}]
    return [h.get("_source", {}) for h in resp["hits"]["hits"]]


def _agg_rows(aggs: dict, prefix: dict) -> list[dict]:
    row = dict(prefix)
    bucket_aggs = []
    for name, val in aggs.items():
        if not isinstance(val, dict):
            continue
        if "buckets" in val:
            bucket_aggs.append((name, val["buckets"]))
        elif "value" in val:
            row[name] = val["value"]
        elif "hits" in val:
            row[name] = [h.get("_source") for h in val["hits"]["hits"]]
        elif "doc_count" in val:      # nested / filter wrapper
            inner = {k: v for k, v in val.items() if k != "doc_count"}
            if any(isinstance(v, dict) for v in inner.values()):
                bucket_aggs.append((name, [dict(inner, key=None, doc_count=val["doc_count"], _wrapper=True)]))
            else:
                row[f"{name}.doc_count"] = val["doc_count"]
        elif {"count", "min", "max", "avg", "sum"} <= set(val):
            for k in ("count", "min", "max", "avg", "sum"):
                row[f"{name}.{k}"] = val[k]
    if not bucket_aggs:
        return [row]
    rows = []
    name, buckets = bucket_aggs[0]
    for b in buckets:
        base = dict(row)
        if not b.get("_wrapper"):
            base[name] = b["key"]
            base[f"{name}.doc_count"] = b["doc_count"]
        sub = {k: v for k, v in b.items() if k not in ("key", "doc_count", "_wrapper", "key_as_string")}
        rows.extend(_agg_rows(sub, base) if sub else [base])
    return rows


class InMemoryESExecutor(Executor):
    def __init__(self, engine: InMemoryES, default_index: str | None = None):
        self.engine, self.default_index = engine, default_index

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        q = parse_es(query)
        if not q.index:
            idx = self.default_index
            if idx is None and len(self.engine.data.get(db_id, {})) == 1:
                idx = next(iter(self.engine.data[db_id]))
            q = type(q)(idx, q.endpoint, q.body)
        if not q.index:
            raise QueryError("es: query has no index")
        if q.endpoint == "_count":
            resp = self.engine.count(db_id, q.index, q.body)
        else:
            resp = self.engine.search(db_id, q.index, q.body)
        return response_to_rows(q, resp)
