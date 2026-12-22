"""Keep only Cypher test questions whose gold query runs on the database server.

Text2Cypher rows point at Neo4j demo databases. Some of those are no longer
served (or refuse the alias as login: ``Unauthorized``), and some rows carry only
a schema hash (``schema-...``) instead of a database alias. Their gold query
cannot run, so they are excluded from accuracy anyway; this removes them from
the test file so every method is scored on the same executable questions.

The training pool is not touched (no moved rows, no retraining needed).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from nl2xq.data.examples import Example
from nl2xq.eval.execution import safe_execute
from nl2xq.langs.base import Executor


def _reason(err: str) -> str:
    e = err.lower()
    if "no database alias" in e:
        return "no database alias"
    if "unauthorized" in e or "authentication" in e:
        return "database refuses login (unauthorized)"
    if "database does not exist" in e or "databasenotfound" in e:
        return "database does not exist"
    if "timeout" in e or "timed out" in e:
        return "timeout"
    if "syntax" in e:
        return "gold syntax error"
    return "other error"


def executable_test(test: list[Example], executor: Executor, drop_empty: bool = False,
                    progress: Any = None) -> tuple[list[Example], dict[str, Any]]:
    """(kept examples, report). One cheap probe per database first, so a database
    that refuses every query costs one request, then each remaining gold query."""
    db_err: dict[str, str] = {}
    for db in sorted({e.db_id for e in test}):
        if not db or db.startswith("schema-"):
            db_err[db] = "no database alias"
            continue
        o = safe_execute(executor, "RETURN 1 AS ok", db)
        if not o.ok:
            db_err[db] = o.error or "error"
    kept, why = [], Counter()
    per_db: dict[str, Counter] = defaultdict(Counter)
    for i, e in enumerate(test):
        if e.db_id in db_err:
            r = _reason(db_err[e.db_id])
        else:
            o = safe_execute(executor, e.query, e.db_id)
            r = "" if o.ok else _reason(o.error or "")
            if not r and drop_empty and not o.rows:
                r = "empty gold result"
        if r:
            why[r] += 1
            per_db[e.db_id or "(none)"][r] += 1
        else:
            kept.append(e)
        if progress is not None:
            progress.update(1)
    cats_before = Counter(str(e.meta.get("category") or "") for e in test)
    cats_after = Counter(str(e.meta.get("category") or "") for e in kept)
    report = {
        "n_before": len(test), "n_after": len(kept), "dropped": dict(why.most_common()),
        "unusable_databases": {db: _reason(err) for db, err in sorted(db_err.items()) if db and
                               not db.startswith("schema-")},
        "per_category": {c: {"before": cats_before[c], "after": cats_after[c]} for c in sorted(cats_before)},
        "dropped_per_database": {db: dict(c) for db, c in sorted(per_db.items(), key=lambda kv: -sum(kv[1].values()))},
    }
    return kept, report
