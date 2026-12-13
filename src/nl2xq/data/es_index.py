"""Load MongoDB documents (e.g. ``sample_mflix.movies``) into Elasticsearch so the
ES gold queries can be executed.

The mapping comes from the project schema (``resources/schemas/*.json``):
keyword strings, analysed text for ``text`` fields, numbers / dates with
``ignore_malformed`` (sample_mflix has a few dirty values such as ``year:
"2012è"`` or ``imdb.rating: ""``).  Fields that are not in the schema are kept
in ``_source`` but not indexed (``dynamic: false``).
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Iterable, Iterator

from nl2xq.data.schema import Schema


def _get(doc: dict, path: str) -> list[Any]:
    """All values found at a dotted path (arrays are flattened)."""
    cur: list[Any] = [doc]
    for part in path.split("."):
        nxt: list[Any] = []
        for v in cur:
            if isinstance(v, list):
                v = [x for x in v if isinstance(x, dict)]
                nxt.extend(x[part] for x in v if part in x)
            elif isinstance(v, dict) and part in v:
                nxt.append(v[part])
        cur = nxt
    out: list[Any] = []
    for v in cur:
        out.extend(v if isinstance(v, list) else [v])
    return out


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) or (isinstance(v, float) and v.is_integer())


def mapping_from_schema(schema: Schema, entity: str, docs: Iterable[dict] | None = None) -> dict:
    """ES mapping for one entity.  With ``docs``, number fields whose values are
    all whole numbers become ``long`` (so terms buckets read 1999, not 1999.0);
    otherwise ``double``."""
    ent = schema.entity(entity)
    if ent is None:
        raise KeyError(f"{entity!r} not in schema {schema.db_id} ({sorted(schema.entities)})")
    docs = list(docs) if docs is not None else None
    props: dict[str, Any] = {}
    for f in ent.fields.values():
        if f.dtype == "object":
            continue
        if f.dtype == "number":
            vals = [v for d in docs or () for v in _get(d, f.path)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
            whole = bool(vals) and all(_is_int(v) for v in vals)
            m: dict[str, Any] = {"type": "long" if whole else "double", "ignore_malformed": True}
        elif f.dtype == "date":
            m = {"type": "date", "ignore_malformed": True,
                 "format": "strict_date_optional_time||yyyy-MM-dd HH:mm:ss.SSSSSSSSS||epoch_millis"}
        elif f.dtype == "bool":
            m = {"type": "boolean"}
        elif f.text:
            m = {"type": "text"}
            if f.keyword_subfield:
                m["fields"] = {f.keyword_subfield: {"type": "keyword", "ignore_above": 512}}
        else:
            m = {"type": "keyword", "ignore_above": 2048}
        node = props
        parts = f.path.split(".")
        for i, part in enumerate(parts[:-1]):
            nested = f.es_nested == ".".join(parts[: i + 1])
            obj = node.setdefault(part, {"type": "nested" if nested else "object", "properties": {}})
            node = obj["properties"]
        node[parts[-1]] = m
    return {"dynamic": False, "properties": props}


def to_es_doc(doc: Any) -> Any:
    """BSON-ish values -> JSON values ES accepts (ObjectId -> str, datetime -> ISO)."""
    if isinstance(doc, dict):
        return {k: to_es_doc(v) for k, v in doc.items() if k != "_id"}
    if isinstance(doc, list):
        return [to_es_doc(v) for v in doc]
    if isinstance(doc, (_dt.datetime, _dt.date)):
        return doc.isoformat()
    if isinstance(doc, float) and doc != doc:      # NaN
        return None
    if doc is None or isinstance(doc, (str, int, float, bool)):
        return doc
    return str(doc)                                # ObjectId, Decimal128, ...


def _actions(docs: Iterable[dict], index: str) -> Iterator[dict]:
    for d in docs:
        a = {"_index": index, "_source": to_es_doc(d)}
        if "_id" in d:
            a["_id"] = str(d["_id"])
        yield a


def index_documents(es: Any, docs: list[dict], index: str, mapping: dict,
                    recreate: bool = False, chunk_size: int = 1000) -> dict[str, int]:
    """Create ``index`` with ``mapping`` and bulk-load ``docs``.  Returns counts."""
    from elasticsearch import helpers
    if es.indices.exists(index=index):
        if not recreate:
            raise FileExistsError(f"index {index!r} exists; pass --recreate to drop and reload it")
        es.indices.delete(index=index)
    es.indices.create(index=index, mappings=mapping)
    ok, errors = helpers.bulk(es, _actions(docs, index), chunk_size=chunk_size,
                              raise_on_error=False, stats_only=False)
    es.indices.refresh(index=index)
    return {"indexed": int(ok), "failed": len(errors) if isinstance(errors, list) else int(errors)}
