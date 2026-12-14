"""Loaders that normalise raw datasets into :class:`Example` records.

Column names differ between releases, so each loader tries a list of candidate
keys. Supported files: ``.json`` (list), ``.jsonl``, ``.csv``, ``.parquet``.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from nl2xq.data.examples import Example
from nl2xq.data.schema import Schema, from_neo4j_text

Q_KEYS = ["question", "nl", "nl_query", "natural_language", "utterance", "text", "input"]
DB_KEYS = ["db_id", "database", "db", "database_reference_alias", "db_name", "dataset"]
ID_KEYS = ["id", "instance_id", "qid", "idx", "uid"]
QUERY_KEYS = {
    "mql": ["mql", "query", "mongo_query", "mongodb_query", "output", "target"],
    "cypher": ["cypher", "query", "output", "target"],
    "es": ["es", "es_query", "dsl", "query", "elasticsearch_query", "output"],
    "sql": ["query", "sql", "SQL"],
}


CATEGORIES = ("aggregation", "filtering", "grouping", "multi_operation", "projection",
              "relationship_joins", "sorting_limits")


def read_category_dir(path: str | Path) -> list[dict[str, Any]]:
    """Read a directory with one file per category (``aggregation.csv``,
    ``filtering.csv``, ...). The file name is the category: it is written to
    each row's ``category`` (a differing ``category`` column is overridden and
    counted in ``read_category_dir.conflicts``). Rows without an id get
    ``<category>-<row>``, which stays stable when files are re-exported."""
    path = Path(path)
    files = sorted(f for f in path.iterdir()
                   if f.is_file() and f.suffix.lower() in (".csv", ".jsonl", ".json", ".parquet")
                   and not f.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"no category files in {path}")
    unknown = [f.stem for f in files if f.stem not in CATEGORIES]
    if unknown:
        raise ValueError(f"{path}: files {unknown} are not categories {list(CATEGORIES)}")
    rows: list[dict[str, Any]] = []
    conflicts = 0
    for f in files:
        for i, r in enumerate(read_rows(f)):
            r = dict(r)
            old = str(r.get("category") or "").strip()
            if old and old != f.stem:
                conflicts += 1
            r["category"] = f.stem
            if not _first(r, ID_KEYS):
                r["id"] = f"{f.stem}-{i}"
            rows.append(r)
    read_category_dir.conflicts = conflicts  # type: ignore[attr-defined]
    return rows


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.is_dir():
        return read_category_dir(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist (expected a file, or a folder with one "
                                "CSV per category)")
    suf = path.suffix.lower()
    if suf == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    if suf == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in ("data", "examples", "train", "rows"):
                if isinstance(data.get(k), list):
                    return data[k]
            raise ValueError(f"{path}: cannot find example list")
        return data
    if suf == ".csv":
        csv.field_size_limit(1 << 30)   # Cypher schema texts can be long
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if suf == ".parquet":
        import pandas as pd  # optional
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"{path}: unsupported file type {suf or '(none)'}; use .csv, .jsonl, .json, "
                     ".parquet or a folder of category CSVs")


def _first(row: dict, keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


def load_generic(path: str | Path, language: str, prefix: str = "",
                 query_keys: list[str] | None = None, keep_meta: Iterable[str] = ()) -> list[Example]:
    out = []
    for i, row in enumerate(read_rows(path)):
        q = _first(row, Q_KEYS)
        query = _first(row, query_keys or QUERY_KEYS[language])
        if q is None or query is None:
            continue
        if not isinstance(query, str):
            query = json.dumps(query, ensure_ascii=False)
        rid = _first(row, ID_KEYS, i)
        meta = {k: row[k] for k in keep_meta if k in row}
        out.append(Example(f"{prefix}{rid}", str(q).strip(), query.strip(), language,
                           str(_first(row, DB_KEYS, "")), meta))
    return out


def _set_db(exs: list[Example], db_id: str | None) -> list[Example]:
    if db_id:
        for e in exs:
            e.db_id = e.db_id or db_id
    return exs


def load_m2q2(path: str | Path, db_id: str | None = None, prefix: str = "m2q2-") -> list[Example]:
    """M2Q2 (or its test split: ``category,question,query`` CSV). ``db_id`` fills
    in a database for rows that carry none (e.g. ``sample_mflix``)."""
    return _set_db(load_generic(path, "mql", prefix,
                                keep_meta=["collection", "split", "complexity", "category"]), db_id)


def _norm_q(q: str) -> str:
    return " ".join(q.lower().replace("?", " ").split())


def pair_by_question(es_examples: list[Example], mql_examples: list[Example]) -> int:
    """Set ``meta['mql_id']`` on ES examples whose question text matches an MQL
    example (case/whitespace-insensitive). Returns the number of pairs."""
    idx: dict[str, Example] = {}
    for m in mql_examples:
        idx.setdefault(_norm_q(m.question), m)
    n = 0
    for e in es_examples:
        m = idx.get(_norm_q(e.question))
        if m is not None and not e.meta.get("mql_id"):
            e.meta["mql_id"] = m.id
            n += 1
    return n


def load_es_m2q2(path: str | Path, db_id: str | None = None,
                 mql_examples: list[Example] | None = None, prefix: str = "es-") -> list[Example]:
    """Elasticsearch translation of M2Q2. Rows may carry the id of the source
    MQL example (``mql_id`` / ``source_id``); otherwise, when ``mql_examples`` is
    given, ES rows are paired with MQL rows by question text."""
    exs = _set_db(load_generic(path, "es", prefix, keep_meta=["mql_id", "source_id", "mql", "category"]), db_id)
    for e in exs:
        src = e.meta.get("mql_id") or e.meta.get("source_id")
        if src is not None and not str(src).startswith("m2q2-"):
            e.meta["mql_id"] = f"m2q2-{src}"
        elif src is not None:
            e.meta["mql_id"] = str(src)
    if mql_examples:
        pair_by_question(exs, mql_examples)
    return exs


_FEWSHOT = re.compile(r"\*\*Fewshot\*\*|^\s*:?Fewshot\s*\{|\(:Fewshot\b", re.I | re.M)
_FUNCTIONAL_PREFIXES = ("graph schema: relevant node labels", "relevant node labels and their properties")


def schema_issues(schema_text: str, data_source: str | None = None) -> list[str]:
    """Schema problems that make a Text2Cypher row unusable for evaluation.

    * ``schema_fewshot`` -- the schema contains a ``Fewshot`` node label whose
      property values are example questions/Cypher queries (the companies
      database: Person, Organization, ...): the prompt would leak solutions.
    * ``functional_partial_schema`` -- the "functional cypher" synthetic rows:
      the schema lists only the one or two labels/properties used by the query
      ("Graph schema: Relevant node labels and their properties ..."), not the
      database, and the rows have no database to run on.
    * ``no_schema`` (added by :func:`load_text2cypher`) -- empty schema text and
      no other row of the same database has one.
    """
    out = []
    if _FEWSHOT.search(schema_text or ""):
        out.append("schema_fewshot")
    if (schema_text or "").lstrip().lower().startswith(_FUNCTIONAL_PREFIXES) \
            or "functional_cypher" in str(data_source or "").lower():
        out.append("functional_partial_schema")
    return out


def _ws(x: Any) -> str:
    return " ".join(str(x).split())


def _blank(v: Any) -> bool:
    return v is None or str(v).strip().lower() in ("", "nan", "none")


class _AliasIndex:
    """Schema text and database alias from the original Text2Cypher release
    file(s), for files that lack them (e.g. category CSVs with only question,
    cypher, instance_id). Rows are matched by ``instance_id``, then by
    (question, cypher); aliases also by question alone, then by schema text
    (each demo database has one schema). A key is used only if it points to one
    alias."""

    def __init__(self, paths: str | Path | list) -> None:
        if isinstance(paths, (str, Path)):
            paths = [p for p in str(paths).split(",") if p.strip()]
        self.iid: dict[str, tuple[str | None, str]] = {}          # instance_id -> (alias, schema)
        self.pair: dict[tuple[str, str], set] = {}
        self.pair_schema: dict[tuple[str, str], str] = {}
        self.question: dict[str, set] = {}
        self.schema: dict[str, set] = {}
        for path in paths:
            for row in read_rows(path):
                q, cy = _first(row, Q_KEYS), _first(row, QUERY_KEYS["cypher"])
                if not q or not cy:
                    continue
                alias = row.get("database_reference_alias")
                alias = None if _blank(alias) else str(alias)
                stext = "" if _blank(row.get("schema")) else str(row["schema"])
                if not _blank(row.get("instance_id")):
                    self.iid[str(row["instance_id"])] = (alias, stext)
                key = (_ws(q), _ws(cy))
                self.pair.setdefault(key, set()).add(alias)
                if stext:
                    self.pair_schema.setdefault(key, stext)
                if alias:
                    self.question.setdefault(_ws(q), set()).add(alias)
                    if stext:
                        self.schema.setdefault(_ws(stext), set()).add(alias)

    def schema_for(self, iid: Any, q: Any, cy: Any) -> tuple[str, str]:
        """(schema text, how) for a row that has none."""
        if not _blank(iid) and str(iid) in self.iid and self.iid[str(iid)][1]:
            return self.iid[str(iid)][1], "instance_id"
        st = self.pair_schema.get((_ws(q), _ws(cy)), "")
        return st, ("exact" if st else "not_found")

    def lookup(self, q: Any, cy: Any, schema: Any, iid: Any = None) -> tuple[str | None, str]:
        if not _blank(iid) and str(iid) in self.iid:
            alias = self.iid[str(iid)][0]
            if alias:
                return alias, "instance_id"
        hit = self.pair.get((_ws(q), _ws(cy)))
        named = {a for a in hit or () if a}
        if len(named) == 1:
            return next(iter(named)), "exact"
        for how, table, key in (("question", self.question, _ws(q)),
                                ("schema", self.schema, _ws(schema or ""))):
            cands = table.get(key) or set()
            if key and len(cands) == 1:
                return next(iter(cands)), how
        if hit is not None or (not _blank(iid) and str(iid) in self.iid):
            return None, "found_without_alias"
        return None, "not_found"


def load_text2cypher(path: str | Path, alias_source: str | Path | list | None = None,
                     prefix: str = "t2c-") -> tuple[list[Example], dict[str, Schema]]:
    """Neo4j Text2Cypher (2024/2025). Returns examples and per-database schemas
    parsed from the ``schema`` column. If the file has no
    ``database_reference_alias`` (or ``schema``) column, ``alias_source`` (the
    original Text2Cypher release, e.g. its parquet files) is used to recover
    them by ``instance_id``, then (question, cypher); the alias also by the
    question alone, then the schema text;
    several files may be given (list or comma-separated). It is what the Neo4j
    demo server needs for execution. Remaining rows get a synthetic db id from
    the schema text hash. How each row was matched is counted in
    ``load_text2cypher.alias_stats``."""
    rows = read_rows(path)
    aliases = _AliasIndex(alias_source) if alias_source else None
    stats: Counter = Counter()
    schema_stats: Counter = Counter()
    exs: list[Example] = []
    schemas: dict[str, Schema] = {}
    for i, row in enumerate(rows):
        q, cy = _first(row, Q_KEYS), _first(row, QUERY_KEYS["cypher"])
        if q is None or cy is None:
            continue
        stext = "" if _blank(row.get("schema")) else str(row["schema"])
        iid = row.get("instance_id")
        if not stext and aliases is not None:
            stext, how = aliases.schema_for(iid, q, cy)
            schema_stats[how] += 1
        db = _first(row, ["database_reference_alias", "db_id", "database"])
        if _blank(db):
            db = None
        if db:
            stats["in_file"] += 1
        elif aliases is not None:
            db, how = aliases.lookup(q, cy, stext, iid)
            stats[how] += 1
        if not db:
            db = "schema-" + hashlib.md5(stext.encode()).hexdigest()[:10] if stext else ""
        db = str(db)
        if stext and db not in schemas:
            schemas[db] = from_neo4j_text(db, stext)
        rid = _first(row, ID_KEYS, i)
        exs.append(Example(f"{prefix}{rid}", str(q).strip(), str(cy).strip(), "cypher", db,
                           {"data_source": row.get("data_source"),
                            "orig_split": row.get("split") or row.get("type"),
                            "category": row.get("category"),
                            "schema_issues": schema_issues(stext, row.get("data_source"))}))
    # rows whose database has no schema text anywhere in the file: the prompt
    # would be empty, so they are flagged and removed by audit-cypher
    for e in exs:
        if e.db_id not in schemas:
            e.meta["schema_issues"] = list(e.meta["schema_issues"]) + ["no_schema"]
    n_missing = sum(1 for e in exs if e.db_id not in schemas)
    if n_missing:
        stats["no_schema"] = n_missing
    load_text2cypher.alias_stats = dict(stats)  # type: ignore[attr-defined]
    load_text2cypher.schema_stats = dict(schema_stats)  # type: ignore[attr-defined]
    return exs, schemas
