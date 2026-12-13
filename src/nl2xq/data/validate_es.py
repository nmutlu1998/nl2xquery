"""Validate the Elasticsearch translation of M2Q2 by execution agreement with MQL.

Each ES example is paired with its source MQL example (``meta['mql_id']``); both
are executed over the *same* documents (MongoDB / mongomock vs. Elasticsearch /
the in-memory emulator) and the normalised results are compared.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.eval.execution import gold_is_ordered, results_match, safe_execute
from nl2xq.langs.base import Executor

STATUSES = ["agree", "agree_unordered_only", "agree_empty", "es_error", "mql_error",
            "size_truncation", "rowcount_mismatch", "value_mismatch", "unpaired"]


@dataclass
class ValidationReport:
    status: dict[str, str] = field(default_factory=dict)       # es id -> status
    detail: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        c = Counter(self.status.values())
        n_all = len(self.status)
        n = n_all - c["unpaired"]          # rates are over the examples that have an MQL twin
        agree = c["agree"] + c["agree_empty"]
        return {"n": n_all, "n_paired": n, "counts": {s: c[s] for s in STATUSES if c[s]},
                "agreement": agree / max(n, 1),
                "agreement_non_empty": c["agree"] / max(n - c["agree_empty"], 1),
                "empty_gold_share": c["agree_empty"] / max(n, 1)}


def load_documents(root: str | Path) -> dict[str, dict[str, list[dict]]]:
    """``root/<db_id>/<collection>.json|jsonl`` -> ``{db_id: {collection: docs}}``."""
    root = Path(root)
    data: dict[str, dict[str, list[dict]]] = {}
    for db_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(db_dir.iterdir()):
            if f.suffix == ".jsonl":
                docs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
            elif f.suffix == ".json":
                docs = json.loads(f.read_text(encoding="utf-8"))
            else:
                continue
            data.setdefault(db_dir.name, {})[f.stem] = docs
    if not data:
        raise FileNotFoundError(f"no <db_id>/<collection>.json(l) files under {root}")
    return data


def mongomock_client(data: dict[str, dict[str, list[dict]]]):
    import copy

    import mongomock
    client = mongomock.MongoClient()
    for db, colls in data.items():
        for c, docs in colls.items():
            if docs:
                client[db][c].insert_many(copy.deepcopy(docs))
    return client


def validate(es_examples: list[Example], mql_by_id: dict[str, Example], es_exec: Executor,
             mql_exec: Executor, allow_extra_columns: bool = True) -> ValidationReport:
    rep = ValidationReport()
    for ex in es_examples:
        src = mql_by_id.get(str(ex.meta.get("mql_id")))
        if src is None:
            rep.status[ex.id] = "unpaired"
            continue
        g = safe_execute(mql_exec, src.query, src.db_id)
        p = safe_execute(es_exec, ex.query, ex.db_id or src.db_id)
        if not g.ok:
            rep.status[ex.id], rep.detail[ex.id] = "mql_error", g.error or ""
            continue
        if not p.ok:
            rep.status[ex.id], rep.detail[ex.id] = "es_error", p.error or ""
            continue
        ordered = gold_is_ordered("mql", src.query)
        if results_match(g.rows, p.rows, ordered, allow_extra_columns):
            rep.status[ex.id] = "agree_empty" if not g.rows else "agree"
        elif ordered and results_match(g.rows, p.rows, False, allow_extra_columns):
            rep.status[ex.id] = "agree_unordered_only"
        elif len(p.rows) == 10 and len(g.rows) > 10 and '"size"' not in ex.query:
            rep.status[ex.id] = "size_truncation"
            rep.detail[ex.id] = f"mql rows={len(g.rows)}, es rows=10 (default size)"
        elif len(p.rows) != len(g.rows):
            rep.status[ex.id] = "rowcount_mismatch"
            rep.detail[ex.id] = f"mql rows={len(g.rows)}, es rows={len(p.rows)}"
        else:
            rep.status[ex.id] = "value_mismatch"
            rep.detail[ex.id] = f"mql={str(g.rows[:2])[:150]} es={str(p.rows[:2])[:150]}"
    return rep


# ------------------------------------------------------------------ static lint
_RX_META = set(".*+?[](){}|\\^$")


def lint_es(ex: Example, schema: Any = None) -> list[str]:
    """Static checks for ES gold queries that need no cluster. Flags:

    * ``parse_error``                -- not a valid request
    * ``regexp_literal``             -- ``regexp`` value without any regex
      operator: Lucene regexps are anchored, so ``"screenplay"`` only matches a
      term that *is* ``screenplay`` (``.*screenplay.*`` was probably meant)
    * ``terms_default_size``         -- ``terms`` agg without ``size``: only the
      top 10 buckets are returned
    * ``term_on_text``               -- ``term`` on a field mapped as analysed text
    * ``hits_with_aggs``             -- aggregations without ``size: 0`` (hits
      are returned too; harmless, the answer is read from the aggregations)
    """
    from nl2xq.langs.base import QueryError
    from nl2xq.langs.es import parse_es, strip_keyword
    try:
        q = parse_es(ex.query)
    except QueryError:
        return ["parse_error"]
    flags: list[str] = []

    def walk(o: Any, parent: str = "") -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "regexp" and isinstance(v, dict):
                    for spec in v.values():
                        val = spec.get("value") if isinstance(spec, dict) else spec
                        if isinstance(val, str) and not (set(val) & _RX_META):
                            flags.append("regexp_literal")
                if k == "terms" and parent != "query" and isinstance(v, dict) and "field" in v \
                        and "size" not in v:
                    flags.append("terms_default_size")
                if k == "term" and isinstance(v, dict) and schema is not None:
                    for f in v:
                        fld = schema.field(q.index, f)
                        if fld is not None and fld.text and f == strip_keyword(f):
                            flags.append("term_on_text")
                walk(v, k)
        elif isinstance(o, list):
            for v in o:
                walk(v, parent)

    walk(q.body)
    if (q.body.get("aggs") or q.body.get("aggregations")) and q.body.get("size", 10) != 0:
        flags.append("hits_with_aggs")
    return sorted(set(flags))


def lint_report(examples: list[Example], schemas: dict[str, Any] | None = None) -> dict[str, Any]:
    schemas = schemas or {}
    per = {ex.id: lint_es(ex, schemas.get(ex.db_id)) for ex in examples}
    counts = Counter(f for fs in per.values() for f in fs)
    return {"n": len(examples), "flag_counts": dict(counts.most_common()),
            "flags": {k: v for k, v in per.items() if v}}
