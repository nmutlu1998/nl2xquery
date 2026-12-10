"""MongoDB query language (mongo-shell syntax) adapter."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from nl2xq.data.schema import ARRAY, FLAT, NESTED, Schema
from nl2xq.langs.base import Executor, LanguageAdapter, QueryError, register
from nl2xq.langs.jsobj import JSParser, dumps

_HEAD = re.compile(
    r"""^\s*db\s*(?:\.\s*getCollection\(\s*(['"])(?P<c1>.+?)\1\s*\)|\[\s*(['"])(?P<c2>.+?)\3\s*\]|\.(?P<c3>[A-Za-z_][\w-]*))""")

FIND_METHODS = {"find", "findOne"}
COUNT_METHODS = {"countDocuments", "count", "estimatedDocumentCount"}


@dataclass
class MQLQuery:
    collection: str
    op: str                                 # find | aggregate | count | distinct
    filter: dict = field(default_factory=dict)
    projection: dict | None = None
    sort: dict | None = None
    skip: int | None = None
    limit: int | None = None
    pipeline: list = field(default_factory=list)
    key: str | None = None                  # distinct key
    count_after: bool = False               # find(...).count()

    def to_shell(self) -> str:
        c = f"db.{self.collection}" if re.fullmatch(r"[A-Za-z_]\w*", self.collection) \
            else f'db.getCollection("{self.collection}")'
        if self.op == "aggregate":
            return f"{c}.aggregate({dumps(self.pipeline)})"
        if self.op == "count":
            return f"{c}.countDocuments({dumps(self.filter)})"
        if self.op == "distinct":
            return f"{c}.distinct({dumps(self.key)}, {dumps(self.filter)})"
        s = f"{c}.find({dumps(self.filter)}"
        s += f", {dumps(self.projection)})" if self.projection else ")"
        if self.sort:
            s += f".sort({dumps(self.sort)})"
        if self.skip:
            s += f".skip({self.skip})"
        if self.limit is not None:
            s += f".limit({self.limit})"
        if self.count_after:
            s += ".count()"
        return s


def parse_mql(query: str) -> MQLQuery:
    try:
        return _parse_mql(query)
    except QueryError:
        raise
    except Exception as e:  # noqa: BLE001 - any parser crash is a malformed query
        raise QueryError(f"mql: malformed query ({type(e).__name__}: {e})") from e


def _parse_mql(query: str) -> MQLQuery:
    q = query.strip().rstrip(";")
    m = _HEAD.match(q)
    if not m:
        raise QueryError("MQL must start with db.<collection>")
    coll = m["c1"] or m["c2"] or m["c3"]
    p = JSParser(q, m.end())
    calls: list[tuple[str, list]] = []
    while not p.eof():
        p.expect(".")
        name = p.ident()
        if not name:
            raise QueryError(f"expected method at {p.i}")
        calls.append((name, p.call_args()))
    if not calls:
        raise QueryError("no method call")
    name, args = calls[0]
    out = MQLQuery(coll, "find")
    if name in FIND_METHODS:
        out.filter = args[0] if args else {}
        out.projection = args[1] if len(args) > 1 else None
        if name == "findOne":
            out.limit = 1
    elif name == "aggregate":
        if not args or not isinstance(args[0], list):
            # aggregate(stage1, stage2, ...) legacy form
            out.pipeline = list(args)
        else:
            out.pipeline = args[0]
        out.op = "aggregate"
    elif name in COUNT_METHODS:
        out.op = "count"
        out.filter = args[0] if args else {}
    elif name == "distinct":
        out.op = "distinct"
        if not args:
            raise QueryError("distinct needs a key")
        out.key = args[0]
        out.filter = args[1] if len(args) > 1 else {}
    else:
        raise QueryError(f"unsupported method {name}")
    if not isinstance(out.filter, dict):
        raise QueryError("filter must be an object")
    for cname, cargs in calls[1:]:
        if out.op not in ("find",) and cname not in ("toArray", "pretty"):
            raise QueryError(f"cannot chain {cname} after {name}")
        if cname == "sort":
            out.sort = cargs[0]
        elif cname == "limit":
            out.limit = int(cargs[0])
        elif cname == "skip":
            out.skip = int(cargs[0])
        elif cname in ("project", "projection"):
            out.projection = cargs[0]
        elif cname in ("count", "size", "itcount"):
            out.count_after = True
        elif cname in ("toArray", "pretty"):
            pass
        else:
            raise QueryError(f"unsupported chained method {cname}")
    return out


# ----------------------------------------------------------------- skeleton
_NUM_CTX = {"$limit", "$skip", "limit", "skip", "$sample"}


def _skel(v: Any, ctx: str = "") -> str:
    if isinstance(v, dict):
        parts = []
        for k, x in v.items():
            if k.startswith("$"):
                kk = k
            elif ctx in ("$group",) and k == "_id":
                kk = "_id"
            else:
                kk = "<f" + ".f" * k.count(".") + ">"
            sub = k if k.startswith("$") else ctx if ctx in ("sort", "proj", "$sort", "$project") else ""
            parts.append(f"{kk}:{_skel(x, sub)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(v, list):
        return "[" + ",".join(_skel(x, ctx) for x in v) + "]"
    if isinstance(v, str) and v.startswith("$"):
        return "$<f" + ".f" * v.count(".") + ">"
    if ctx in _NUM_CTX:
        return "<n>"
    if isinstance(v, bool):
        return "<v>"
    if isinstance(v, int) and v in (0, 1, -1) and ctx in ("sort", "proj", "$sort", "$project", "$sum"):
        return str(v)
    if isinstance(v, re.Pattern):
        return "/<re>/"
    return "<v>"


def mql_skeleton(q: MQLQuery) -> str:
    if q.op == "aggregate":
        return "aggregate" + _skel(q.pipeline)
    if q.op == "count":
        return "count" + _skel(q.filter)
    if q.op == "distinct":
        return "distinct(<f>)" + _skel(q.filter)
    s = "find" + _skel(q.filter)
    if q.projection:
        s += _skel(q.projection, "proj")
    if q.sort:
        s += ".sort" + _skel(q.sort, "sort")
    if q.skip:
        s += ".skip(<n>)"
    if q.limit is not None:
        s += ".limit(<n>)"
    if q.count_after:
        s += ".count()"
    return s


# ------------------------------------------------------------ field usage
def iter_field_paths(v: Any, ctx_field: bool = True):
    """Yield referenced field paths (keys and ``$field`` references)."""
    if isinstance(v, dict):
        for k, x in v.items():
            if not k.startswith("$") and k != "_id":
                yield k
            yield from iter_field_paths(x)
    elif isinstance(v, list):
        for x in v:
            yield from iter_field_paths(x)
    elif isinstance(v, str) and v.startswith("$") and not v.startswith("$$"):
        yield v[1:]


def _stage_has(pipeline: list, op: str) -> bool:
    return any(isinstance(s, dict) and op in s for s in pipeline)


@register("mql")
class MQLAdapter(LanguageAdapter):
    def parse(self, query: str) -> MQLQuery:
        return parse_mql(query)

    def skeleton(self, query: str) -> str:
        return mql_skeleton(parse_mql(query))

    def structural_kinds(self, query: str, schema: Schema | None = None) -> set[str]:
        q = parse_mql(query)
        kinds: set[str] = set()
        blob: list[Any] = [q.filter, q.projection or {}, q.sort or {}, q.pipeline]
        if q.key:
            blob.append({q.key: 1})
        for path in iter_field_paths(blob):
            if schema is not None and schema.field(q.collection, path) is not None:
                kinds.add(schema.access_kind(q.collection, path))
            elif "." in path:
                kinds.add(NESTED)
        txt = repr(blob)
        if "$unwind" in txt or "$elemMatch" in txt or "$size" in txt:
            kinds.add(ARRAY)
        if _stage_has(q.pipeline, "$lookup"):
            kinds.add(NESTED)
        return kinds or {FLAT}

    # to_ir / render are attached in nl2xq.langs.mql_ir (T2)
    def to_ir(self, query, schema=None):
        from nl2xq.langs.mql_ir import mql_to_ir
        return mql_to_ir(parse_mql(query), schema)

    def render(self, plan, schema):
        from nl2xq.langs.mql_ir import render_mql
        return render_mql(plan, schema)


# ----------------------------------------------------------------- executor
class MongoExecutor(Executor):
    """Executes MQL on pymongo or mongomock. ``client`` is a MongoClient-like
    object; db name = ``db_id`` (override via ``db_map``)."""

    def __init__(self, client: Any, db_map: dict[str, str] | None = None, max_rows: int = 10000):
        self.client = client
        self.db_map = db_map or {}
        self.max_rows = max_rows

    def execute(self, query: str, db_id: str) -> list[dict[str, Any]]:
        q = parse_mql(query)
        coll = self.client[self.db_map.get(db_id, db_id)][q.collection]
        try:
            if q.op == "count":
                return [{"count": coll.count_documents(q.filter)}]
            if q.op == "distinct":
                return [{q.key: v} for v in coll.distinct(q.key, q.filter)]
            if q.op == "aggregate":
                return list(coll.aggregate(q.pipeline))[: self.max_rows]
            cur = coll.find(q.filter, q.projection)
            if q.sort:
                cur = cur.sort(list(q.sort.items()))
            if q.skip:
                cur = cur.skip(q.skip)
            if q.limit:
                cur = cur.limit(q.limit)
            rows = list(cur)
            if q.count_after:
                return [{"count": len(rows)}]
            return rows[: self.max_rows]
        except QueryError:
            raise
        except Exception as e:  # driver errors -> QueryError
            raise QueryError(f"mongo execution failed: {e}") from e
