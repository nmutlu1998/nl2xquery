"""Result normalisation and execution-match comparison across query languages.

Rows from different engines (Mongo documents, ES hits/buckets, Neo4j records)
are flattened into tables; two results match if there is an injective mapping
from gold columns to predicted columns under which the row multisets (or row
sequences when order matters) are equal.  Extra predicted columns are allowed by
default because ES ``terms`` buckets always carry ``doc_count`` and MQL ``find``
without a projection returns whole documents; set ``allow_extra_columns=False``
for the strict variant (both are reported in the thesis).
"""
from __future__ import annotations

import datetime as _dt
import decimal
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from nl2xq.langs.base import Executor, QueryError

FLOAT_DIGITS = 4


def norm_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return str(v)
        f = round(float(v), FLOAT_DIGITS)
        return int(f) if f.is_integer() else f
    if isinstance(v, (_dt.datetime, _dt.date)):
        s = v.isoformat()
        return s[:-6] if s.endswith("+00:00") else s
    if isinstance(v, (list, tuple)):
        return tuple(norm_value(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((str(k), norm_value(x)) for k, x in v.items()))
    if type(v).__name__ in ("ObjectId",):
        return str(v)
    if isinstance(v, str):
        s = v.strip()
        # ISO date strings with trailing Z / time part from different engines
        if len(s) >= 19 and s[4:5] == "-" and s[10:11] == "T":
            s = s.rstrip("Z")
            if s.endswith(".000"):
                s = s[:-4]
            if s.endswith("+00:00"):
                s = s[:-6]
        return s
    return str(v)


def flatten_row(row: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(row, dict):
        return {prefix or "value": row}
    out: dict[str, Any] = {}
    for k, v in row.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.update(flatten_row(v, key))
        else:
            out[key] = v
    return out


def to_table(rows: Sequence[Any]) -> tuple[list[str], list[tuple]]:
    flat = [flatten_row(r) for r in rows]
    cols: list[str] = []
    for r in flat:
        for k in r:
            if k not in cols:
                cols.append(k)
    # drop auto-generated / empty id columns
    def droppable(c: str) -> bool:
        if c != "_id" and not c.startswith("_id."):
            return False
        vals = [r.get(c) for r in flat]
        return all(v is None for v in vals) or all(type(v).__name__ == "ObjectId" for v in vals if v is not None)
    cols = [c for c in cols if not droppable(c)]
    table = [tuple(norm_value(r.get(c)) for c in cols) for r in flat]
    return cols, table


def _key(v: Any) -> Any:
    return (type(v).__name__ if not isinstance(v, (int, float)) or isinstance(v, bool) else "num", repr(v))


def tables_match(gold: tuple[list[str], list[tuple]], pred: tuple[list[str], list[tuple]],
                 ordered: bool = False, allow_extra_columns: bool = True) -> bool:
    gcols, grows = gold
    pcols, prows = pred
    if len(grows) != len(prows):
        return False
    if not grows:
        return True
    if len(pcols) < len(gcols) or (not allow_extra_columns and len(pcols) != len(gcols)):
        return False

    def colvals(rows, j):
        vals = [r[j] for r in rows]
        return vals if ordered else Counter(map(_key, vals))

    pcv = [colvals(prows, j) for j in range(len(pcols))]
    cands = []
    for i in range(len(gcols)):
        g = colvals(grows, i)
        c = [j for j in range(len(pcols)) if pcv[j] == g]
        if not c:
            return False
        cands.append(c)
    order = sorted(range(len(gcols)), key=lambda i: len(cands[i]))
    gsig = [tuple(map(_key, r)) for r in grows]
    gcmp = gsig if ordered else Counter(gsig)
    assign: dict[int, int] = {}
    used: set[int] = set()
    tries = [0]

    def rec(k: int) -> bool:
        if k == len(order):
            proj = [tuple(_key(r[assign[i]]) for i in range(len(gcols))) for r in prows]
            return (proj if ordered else Counter(proj)) == gcmp
        tries[0] += 1
        if tries[0] > 20000:
            return False
        i = order[k]
        for j in cands[i]:
            if j in used:
                continue
            assign[i] = j
            used.add(j)
            if rec(k + 1):
                return True
            used.discard(j)
        return False

    return rec(0)


@dataclass
class ExecOutcome:
    ok: bool                    # executed without error
    rows: list[Any] | None = None
    error: str | None = None


def safe_execute(executor: Executor, query: str, db_id: str) -> ExecOutcome:
    try:
        return ExecOutcome(True, executor.execute(query, db_id))
    except QueryError as e:
        return ExecOutcome(False, None, str(e))
    except Exception as e:  # noqa: BLE001 - executors must never crash evaluation
        return ExecOutcome(False, None, f"{type(e).__name__}: {e}")


def results_match(gold_rows: Sequence[Any], pred_rows: Sequence[Any], ordered: bool = False,
                  allow_extra_columns: bool = True) -> bool:
    return tables_match(to_table(gold_rows), to_table(pred_rows), ordered, allow_extra_columns)


def gold_is_ordered(language: str, query: str) -> bool:
    """Order matters iff the gold query sorts explicitly."""
    q = query.lower()
    if language == "mql":
        return ".sort(" in q or "$sort" in q
    if language == "cypher":
        return "order by" in q
    if language == "es":
        return '"sort"' in q or '"order"' in q
    if language in ("sql", "sparql"):
        return "order by" in q
    return False
