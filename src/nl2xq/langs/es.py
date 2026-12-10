"""Elasticsearch Query DSL adapter.

Accepted query string formats:
  * Kibana console:  ``GET movies/_search\n{ ...body... }`` (also ``_count``)
  * JSON envelope:   ``{"index": "movies", "body": {...}}``  (``endpoint`` optional)
  * Bare body:       ``{"query": {...}, "aggs": {...}}``      (index unknown)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from nl2xq.data.schema import ARRAY, FLAT, NESTED, Schema
from nl2xq.langs.base import Executor, LanguageAdapter, QueryError, register

FIELD_KEYED = {"term", "terms", "match", "match_phrase", "match_phrase_prefix", "range", "prefix",
               "wildcard", "regexp", "fuzzy", "match_bool_prefix"}
LEAF_PARAMS = {"value", "query", "boost", "operator", "case_insensitive", "gt", "gte", "lt", "lte",
               "format", "minimum_should_match", "fuzziness", "analyzer", "slop", "time_zone"}
AGG_TYPES = {"terms", "avg", "sum", "min", "max", "value_count", "cardinality", "stats",
             "extended_stats", "percentiles", "histogram", "date_histogram", "range", "filter",
             "filters", "nested", "reverse_nested", "top_hits", "bucket_sort", "bucket_selector",
             "composite", "significant_terms", "missing", "global", "avg_bucket", "max_bucket",
             "min_bucket", "sum_bucket", "multi_terms"}

_CONSOLE = re.compile(r"^\s*(GET|POST)\s+/?(?P<index>[^/\s]+)?/?(?P<ep>_search|_count)?\s*(?P<body>[\s\S]*)$",
                      re.I)


@dataclass
class ESQuery:
    index: str | None
    endpoint: str = "_search"
    body: dict = field(default_factory=dict)

    def to_console(self) -> str:
        return f"GET {self.index or '_all'}/{self.endpoint}\n" + json.dumps(self.body, ensure_ascii=False)


def parse_es(query: str | dict) -> ESQuery:
    if isinstance(query, dict):
        obj = query
    else:
        q = query.strip()
        m = _CONSOLE.match(q)
        if m and not q.startswith("{"):
            body = m["body"].strip()
            try:
                b = json.loads(body) if body else {}
            except json.JSONDecodeError as e:
                raise QueryError(f"es: invalid JSON body: {e}") from e
            if not isinstance(b, dict):
                raise QueryError("es: body must be an object")
            return ESQuery(m["index"], (m["ep"] or "_search").lower(), b)
        try:
            obj = json.loads(q)
        except json.JSONDecodeError as e:
            raise QueryError(f"es: invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise QueryError("es: query must be a JSON object")
    if "body" in obj or "index" in obj:
        body = obj.get("body", {k: v for k, v in obj.items() if k not in ("index", "endpoint")})
        idx = obj.get("index")
        if isinstance(idx, list):
            idx = ",".join(idx)
        return ESQuery(idx, obj.get("endpoint", "_search"), body or {})
    return ESQuery(None, "_search", obj)


# ----------------------------------------------------------------- skeleton
def _fmask(name: str) -> str:
    return "<f" + ".f" * name.count(".") + ">"


def _skel_query(q: Any) -> str:
    if isinstance(q, list):
        return "[" + ",".join(_skel_query(x) for x in q) + "]"
    if not isinstance(q, dict):
        return "<v>"
    parts = []
    for k, v in q.items():
        if k in FIELD_KEYED and isinstance(v, dict):
            inner = []
            for fk, fv in v.items():
                if fk in LEAF_PARAMS:
                    inner.append(f"{fk}:<v>")
                    continue
                if isinstance(fv, dict):
                    sub = ",".join(f"{pk}:<v>" for pk in fv if pk in LEAF_PARAMS)
                    inner.append(f"{_fmask(fk)}:{{{sub}}}")
                else:
                    inner.append(f"{_fmask(fk)}:<v>")
            parts.append(f"{k}:{{{','.join(inner)}}}")
        elif k == "exists":
            parts.append("exists:{field:<f>}")
        elif k == "nested":
            parts.append(f"nested:{{path:<f>,query:{_skel_query(v.get('query', {}))}}}")
        elif k in ("multi_match", "query_string", "simple_query_string"):
            parts.append(f"{k}:{{<...>}}")
        elif k in ("bool", "must", "filter", "should", "must_not", "query", "constant_score",
                   "dis_max", "queries", "function_score"):
            parts.append(f"{k}:{_skel_query(v)}")
        elif k == "minimum_should_match":
            parts.append(f"{k}:<v>")
        else:
            parts.append(f"{k}:{_skel_query(v) if isinstance(v, (dict, list)) else '<v>'}")
    return "{" + ",".join(parts) + "}"


def _skel_aggs(aggs: dict) -> str:
    parts = []
    for _name, spec in aggs.items():
        inner = []
        for t, body in spec.items():
            if t in ("aggs", "aggregations"):
                inner.append("aggs:" + _skel_aggs(body))
            elif t == "filter":
                inner.append("filter:" + _skel_query(body))
            elif isinstance(body, dict):
                keys = []
                for bk, bv in body.items():
                    if bk == "field":
                        keys.append("field:<f>")
                    elif bk == "order":
                        keys.append("order:" + json.dumps(bv, sort_keys=True).replace('"', "")
                                    .replace("_count", "_count").replace("_key", "_key"))
                    elif bk == "size":
                        keys.append("size:<n>")
                    elif bk == "path":
                        keys.append("path:<f>")
                    else:
                        keys.append(f"{bk}:<v>")
                inner.append(f"{t}:{{{','.join(keys)}}}")
            else:
                inner.append(f"{t}:<v>")
        parts.append("<a>:{" + ",".join(inner) + "}")
    return "{" + ",".join(parts) + "}"


def _skel_sort(sort: Any) -> str:
    items = sort if isinstance(sort, list) else [sort]
    out = []
    for it in items:
        if isinstance(it, str):
            out.append("<f>")
        elif isinstance(it, dict):
            for k, v in it.items():
                o = v if isinstance(v, str) else (v or {}).get("order", "asc")
                out.append(f"{'_score' if k == '_score' else _fmask(k)}:{o}")
    return "[" + ",".join(out) + "]"


def es_skeleton(q: ESQuery) -> str:
    b = q.body
    parts = [q.endpoint]
    if "query" in b:
        parts.append("query:" + _skel_query(b["query"]))
    if "aggs" in b or "aggregations" in b:
        parts.append("aggs:" + _skel_aggs(b.get("aggs") or b.get("aggregations")))
    if "sort" in b:
        parts.append("sort:" + _skel_sort(b["sort"]))
    if "size" in b:
        parts.append("size:" + ("0" if b["size"] == 0 else "<n>"))
    if "from" in b:
        parts.append("from:<n>")
    if "_source" in b:
        parts.append("_source")
    if "collapse" in b:
        parts.append("collapse")
    return " ".join(parts)


# --------------------------------------------------------- field usage
def iter_query_fields(q: Any, nested_prefix: str | None = None):
    """Yield (field, nested_path_or_None) pairs referenced by a query clause."""
    if isinstance(q, list):
        for x in q:
            yield from iter_query_fields(x, nested_prefix)
        return
    if not isinstance(q, dict):
        return
    for k, v in q.items():
        if k in FIELD_KEYED and isinstance(v, dict):
            for fk in v:
                if fk not in LEAF_PARAMS:
                    yield fk, nested_prefix
        elif k == "exists" and isinstance(v, dict):
            yield v.get("field", ""), nested_prefix
        elif k == "nested" and isinstance(v, dict):
            yield from iter_query_fields(v.get("query", {}), v.get("path"))
        elif k == "multi_match" and isinstance(v, dict):
            for f in v.get("fields", []):
                yield f.split("^")[0], nested_prefix
        elif isinstance(v, (dict, list)):
            yield from iter_query_fields(v, nested_prefix)


def iter_agg_fields(aggs: dict, nested_prefix: str | None = None):
    for spec in (aggs or {}).values():
        np_ = nested_prefix
        for t, body in spec.items():
            if t == "nested":
                np_ = body.get("path")
        for t, body in spec.items():
            if t in ("aggs", "aggregations"):
                yield from iter_agg_fields(body, np_)
            elif t == "filter":
                yield from iter_query_fields(body, np_)
            elif isinstance(body, dict) and "field" in body:
                yield body["field"], np_


def strip_keyword(f: str) -> str:
    return f[:-8] if f.endswith(".keyword") else f


@register("es")
class ESAdapter(LanguageAdapter):
    def parse(self, query: str) -> ESQuery:
        return parse_es(query)

    def skeleton(self, query: str) -> str:
        return es_skeleton(parse_es(query))

    def structural_kinds(self, query: str, schema: Schema | None = None) -> set[str]:
        q = parse_es(query)
        kinds: set[str] = set()
        fields = list(iter_query_fields(q.body.get("query", {})))
        fields += list(iter_agg_fields(q.body.get("aggs") or q.body.get("aggregations") or {}))
        for f, nested in fields:
            f = strip_keyword(f)
            if nested:
                kinds.add(NESTED)
            elif schema is not None and schema.field(q.index, f) is not None:
                kinds.add(schema.access_kind(q.index, f))
            elif "." in f:
                kinds.add(NESTED)
        if schema is not None:
            for f, _ in fields:
                fld = schema.field(q.index, strip_keyword(f))
                if fld is not None and fld.array:
                    kinds.add(ARRAY)
        return kinds or {FLAT}

    def to_ir(self, query, schema=None):
        from nl2xq.langs.es_ir import es_to_ir
        return es_to_ir(parse_es(query), schema)

    def render(self, plan, schema):
        from nl2xq.langs.es_ir import render_es
        return render_es(plan, schema)


class ElasticsearchExecutor(Executor):
    """Runs queries on a live cluster. ``index_map`` maps (db_id, index) to a
    physical index name (default ``f"{db_id}__{index}"`` if ``prefix_db``)."""

    def __init__(self, client: Any, prefix_db: bool = False, max_rows: int = 10000,
                 default_index: str | None = None):
        self.client, self.prefix_db, self.max_rows = client, prefix_db, max_rows
        self.default_index = default_index  # used for bare request bodies

    def physical(self, db_id: str, index: str | None) -> str:
        index = index or self.default_index
        if not index:
            raise QueryError("es: query has no index")
        return f"{db_id}__{index}" if self.prefix_db else index

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        from nl2xq.langs.es_engine import response_to_rows
        q = parse_es(query)
        idx = self.physical(db_id, q.index)
        try:
            if q.endpoint == "_count":
                resp = self.client.count(index=idx, body=q.body or None)
            else:
                resp = self.client.search(index=idx, body=q.body)
            resp = dict(resp)
        except Exception as e:
            raise QueryError(f"es execution failed: {e}") from e
        return response_to_rows(q, resp)[: self.max_rows]
